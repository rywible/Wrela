//! Phase 35 End-to-End Verification Suite:
//! 1. Authoritative multi-word `SoaLayout` + `CartridgeManifest` binary `WrelaCore.Codec` round-trip
//!    (zero 4-byte collapsing: `vec3<fix16>`, `fiber8<i16>`, `fiber8<i32>`, `leech24`, `hv4k`,
//!    `record`, `enum`, `pool`, `@input`/`@output` `channel`, `htable`, `cortex` `cold_bank`,
//!    and `ObservePipe` descriptors).
//! 2. Honest `DeclEval`: `vec3(1, 2, 3).y == 2` (NOT `6`), 3D CSG `shape` + `sdf_raymarch` LOS
//!    occlusion, pure-integer `evalExactFrame` (`3*w*h` RGB8 bytes + deterministic `frameHash`).
//! 3. `forEdge` on `morton3d(4)`, active-masked `pool` (`spawn`/`retire`), bounded ring `channel`
//!    (`push`/`pop`), bounded `HTable` (`ht_put`/`ht_get`), 512-byte `hv4k` VSA ops, `q15` +
//!    real `sheaf_h1`, SOACs (`map`/`reduce`/`scan`/`scatter`), and `hold` shadow slots.
//! 4. All 7 real importable `cartridges/std/` modules (`geometry`, `lattice`, `physics`, `cortex`,
//!    `htable`, `vsa`, `observe`) monomorphized into a live host world and evaluated end-to-end.

use serde_json::Value;
use std::path::{Path, PathBuf};
use std::process::Command;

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

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(tag: &str) -> Self {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let path = std::env::temp_dir().join(format!(
            "wrela_phase35_{tag}_{}_{}",
            std::process::id(),
            nanos
        ));
        let _ = std::fs::remove_dir_all(&path);
        std::fs::create_dir_all(&path).unwrap();
        Self { path }
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.path);
    }
}

fn run_oracle_json(subcmd: &str, src_path: &Path, extra_args: &[&str]) -> (bool, Value) {
    let mut cmd = Command::new(oracle_bin());
    cmd.args([subcmd, "--source", src_path.to_str().unwrap()]);
    for a in extra_args {
        cmd.arg(a);
    }
    let out = cmd.output().expect("spawn wrela-oracle");
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    let v: Value = serde_json::from_str(stdout.trim()).unwrap_or_else(|e| {
        panic!("invalid JSON from {subcmd} ({e}): stdout={stdout} stderr={stderr}")
    });
    (out.status.success(), v)
}

#[test]
fn phase35_soa_layout_multiword_and_manifest_codec_roundtrip() {
    let tmp = TempDir::new("manifest");
    let src = r#"world RichAbiWorld {
  type Packet = record { flags: u8; temp: i16; stamp: i64; };
  type Event = enum { Idle, Move(vec3<fix16>), Tag(u32) };

  index Cell = morton3d(2);
  index Grid = grid2d(4, 4);
  pool Actor = active(max: 8);
  clock fast = @1x;
  clock slow = @4x;

  field pos[Cell] : vec3<fix16> = 0;
  field f16[Cell] : fiber8<i16> = 0;
  field f32[Cell] : fiber8<i32> = 0;
  field lattice[Cell] : leech24 = 0;
  field mem_hv[Cell] : hv4k = 0;
  field pkt[Grid] : Packet = 0;
  field evt[Grid] : Event = 0;

  channel cmds[cap: 4] : u32 @input;
  channel logs[cap: 4] : u32 @output;
  htable lex[cap: 16, probe: 4] : u32 -> i32;

  cortex mind[active: 2 .. 8] {
    hot_state : 256B;
    weights : int4(64) @fast;
    memory : hdc_bundle(4096) @slow;
    cold_bank : flash_slab(64KB, lru: 128KB, delay: 4) @slow;
    plasticity {
      hebbian(rate: 4) @fast;
      homeostasis(target_bps: 2500) @slow;
      consolidate(cold_bank) @slow;
    }
  }

  shape chamber(p: vec3<fix16>) -> fix16 {
    eval(box(256, 256, 256) \ sphere(96), p);
  }

  field fast_sig[Cell] : i32 = 5 @fast;
  field slow_obs[Cell] : i32 = 0 @slow;

  dynamics fast_tick @fast (locality: 0, rewind: none) {
    for c: Cell {
      shear fast_sig[c] += 1;
    }
  }

  dynamics slow_tick @slow (locality: 0, rewind: none) {
    for c: Cell {
      shear slow_obs[c] += hold(fast_sig[c]);
    }
  }

  law pos_zero_check {
    reduce(+, 0, for c: Cell => let p = pos[c]; p.x) == 0;
  }

  probe total_sig {
    reduce(+, 0, for c: Cell => fast_sig[c]);
  }
}
"#;
    let file = tmp.path.join("rich_abi.Wrela");
    std::fs::write(&file, src).unwrap();

    let (ok, v) = run_oracle_json("manifest-v2", &file, &[]);
    assert!(ok && v["ok"] == true, "manifest-v2 failed: {v}");
    assert_eq!(v["codecRoundtrip"], true, "Codec round-trip must pass: {v}");
    assert!(v["codecBytes"].as_u64().unwrap() > 100);

    // Determinism check: second run yields identical abiHash and bytes
    let (ok2, v2) = run_oracle_json("manifest-v2", &file, &[]);
    assert!(ok2);
    assert_eq!(v["manifest"]["abiHash"], v2["manifest"]["abiHash"]);
    assert_eq!(v["codecBytes"], v2["codecBytes"]);

    let m = &v["manifest"];
    let cols = m["columns"].as_array().unwrap();
    let find_col = |name: &str| {
        cols.iter()
            .find(|c| c["name"].as_str() == Some(name))
            .unwrap_or_else(|| panic!("missing SoA column {name} in {cols:?}"))
    };

    // vec3<fix16> -> 3 separate 64B-aligned columns of exact 2-byte width (NOT collapsed!)
    for axis in ["x", "y", "z"] {
        let c = find_col(&format!("field.pos.{axis}"));
        assert_eq!(c["elemBytes"], 2, "vec3<fix16>.{axis} must be 2B");
        assert_eq!(c["card"], 8, "morton3d(2) has 8 cells");
        assert_eq!(c["off"].as_u64().unwrap() % 64, 0, "64B aligned");
    }

    // fiber8<i16> = contiguous 16 B, fiber8<i32> = contiguous 32 B, leech24 = 48 B, hv4k = 512 B
    assert_eq!(find_col("field.f16")["elemBytes"], 16);
    assert_eq!(find_col("field.f32")["elemBytes"], 32);
    assert_eq!(find_col("field.lattice")["elemBytes"], 48);
    assert_eq!(find_col("field.mem_hv")["elemBytes"], 512);

    // record leaf fields have exact byte widths (1, 2, 8)
    assert_eq!(find_col("field.pkt.flags")["elemBytes"], 1);
    assert_eq!(find_col("field.pkt.temp")["elemBytes"], 2);
    assert_eq!(find_col("field.pkt.stamp")["elemBytes"], 8);

    // enum has .__tag (4B) + .__payload (1B × 6B = vec3<fix16>)
    assert_eq!(find_col("field.evt.__tag")["elemBytes"], 4);
    assert_eq!(find_col("field.evt.__payload")["elemBytes"], 1);
    assert_eq!(find_col("field.evt.__payload")["card"], 16 * 6);

    // channels placed in true Segment.input and Segment.output
    assert_eq!(find_col("channel.cmds.ring")["seg"], "input");
    assert_eq!(find_col("channel.logs.ring")["seg"], "output");
    assert_eq!(m["channels"].as_array().unwrap().len(), 2);

    // pool, htable, coldBanks, observePipes, probes, laws present
    assert_eq!(m["pools"].as_array().unwrap().len(), 1);
    assert_eq!(m["htables"].as_array().unwrap().len(), 1);
    assert_eq!(m["coldBanks"].as_array().unwrap().len(), 1);
    assert_eq!(m["coldBanks"][0]["delayTicks"], 4);
    assert_eq!(m["observePipes"].as_array().unwrap().len(), 1);
    assert_eq!(m["observePipes"][0]["shape"], "chamber");
    assert_eq!(m["observePipes"][0]["whtTileSize"], 8);
    assert_eq!(m["probes"].as_array().unwrap().len(), 1);
    assert_eq!(m["laws"].as_array().unwrap().len(), 1);
}

#[test]
fn phase35_honest_eval_vec3_sdf_raymarch_exact_frame_and_morton3d() {
    let tmp = TempDir::new("eval_3d");
    let src = r#"world Honest3D {
  index Cell = morton3d(4);
  index Edge = neighbors(Cell, radius: 1);
  clock fast = @1x;

  field hits[Cell] : i32 = 0;
  field deg[Cell] : i32 = 0;

  shape wall_scene(p: vec3<fix16>) -> fix16 {
    let wall = box(256, 256, 32) @ move(0, 0, 512);
    eval(wall, p);
  }

  step make_v() -> vec3<fix16> {
    vec3(1, 2, 3)
  }

  dynamics tick @fast (locality: 1, rewind: none) {
    for (u, v): Edge {
      shear deg[u] += 1;
    }
  }

  probe vec3_x { make_v().x; }
  probe vec3_y { make_v().y; }
  probe vec3_z { make_v().z; }
  probe los_hit { sdf_raymarch(wall_scene, vec3(0, 0, 0), vec3(0, 0, 256), 32); }
  probe los_miss { sdf_raymarch(wall_scene, vec3(0, 0, 0), vec3(256, 0, 0), 32); }
  probe total_morton3d_edges { reduce(+, 0, for c: Cell => deg[c]); }
}
"#;
    let file = tmp.path.join("honest_3d.Wrela");
    std::fs::write(&file, src).unwrap();

    let (ok, v) = run_oracle_json(
        "eval-v2",
        &file,
        &["--ticks", "1", "--frame-w", "16", "--frame-h", "16"],
    );
    assert!(ok && v["ok"] == true, "eval-v2 failed: {v}");

    // Exit gate: vec3(1, 2, 3).y MUST evaluate to 2 (NOT 6)!
    assert_eq!(v["probes"]["vec3_x"], 1);
    assert_eq!(v["probes"]["vec3_y"], 2);
    assert_eq!(v["probes"]["vec3_z"], 3);

    // 3D SDF LOS occlusion: ray into wall hits (`>= 0`), ray along +X misses (`-1`)
    assert!(
        v["probes"]["los_hit"].as_i64().unwrap() >= 0,
        "expected LOS hit: {v}"
    );
    assert_eq!(v["probes"]["los_miss"], -1, "expected LOS miss: {v}");

    // Real 3D morton3d(4) radius-1 edges: 8 corners×7 + 24 edges×11 + 24 faces×17 + 8 interiors×26 = 936
    assert_eq!(
        v["probes"]["total_morton3d_edges"], 936,
        "morton3d(4) radius-1 must have exact 936 directed 3D Moore neighbor edges: {v}"
    );

    // Pure-integer reference pixel evaluator `evalExactFrame`: 16×16×3 = 768 bytes, deterministic hash
    assert_eq!(v["frame"]["width"], 16);
    assert_eq!(v["frame"]["height"], 16);
    assert_eq!(v["frame"]["rgbBytes"], 16 * 16 * 3);
    let hash1 = v["frame"]["frameHash"].as_u64().unwrap();
    assert_ne!(hash1, 0);

    let (ok2, v2) = run_oracle_json(
        "eval-v2",
        &file,
        &["--ticks", "1", "--frame-w", "16", "--frame-h", "16"],
    );
    assert!(ok2);
    assert_eq!(v2["frame"]["frameHash"].as_u64().unwrap(), hash1);
}

#[test]
fn phase35_pool_channel_htable_vsa_soac_hold_and_sheaf_h1() {
    let tmp = TempDir::new("runtime_features");
    let src = r#"world RuntimeFeatures {
  index Cell = fin(4);
  index Edge = neighbors(Cell, radius: 1);
  pool Unit = active(max: 4);
  clock fast = @1x;
  clock slow = @4x;

  field vals[Cell] : i32 = 2;
  field scattered[Cell] : i32 = 0;
  field unit_hp[Unit] : i32 = 10;
  field fast_counter[Cell] : i32 = 3 @fast;
  field slow_shadow[Cell] : i32 = 0 @slow;
  entity node[Cell] { belief: i32; }
  channel pipe[cap: 4] : i32 @output;
  htable kv[cap: 8, probe: 4] : u32 -> i32;

  dynamics fast_step @fast (locality: 1, rewind: none) {
    spawn Unit(1);
    for u: Unit {
      shear unit_hp[u] += 5;
    }
    push pipe(42);
    let ok1 = ht_put(kv, 7, 99);
    let ok2 = ht_put(kv, 15, 123);
    for c: Cell {
      let sc = scatter(+, scattered, c, vals[c]);
      shear fast_counter[c] += 1;
      shear node[c].belief += to_i32(c) * 3;
    }
  }

  dynamics slow_step @slow (locality: 0, rewind: none) {
    for c: Cell {
      shear slow_shadow[c] += hold(fast_counter[c]);
    }
  }

  probe kv_hit_7 { ht_get(kv, 7); }
  probe kv_hit_15 { ht_get(kv, 15); }
  probe kv_miss { ht_get(kv, 999); }
  probe scattered_sum { reduce(+, 0, for c: Cell => scattered[c]); }
  probe scan_total { reduce(+, 0, scan(+, 0, map(c: Cell => vals[c]))); }
  probe active_unit_hp { reduce(+, 0, for u: Unit => unit_hp[u]); }
  probe sheaf_obstruction { sheaf_h1(node[*].belief, Edge); }
  probe hold_sum { reduce(+, 0, for c: Cell => slow_shadow[c]); }
}
"#;
    let file = tmp.path.join("runtime_features.Wrela");
    std::fs::write(&file, src).unwrap();

    let (ok, v) = run_oracle_json("eval-v2", &file, &["--ticks", "5"]);
    assert!(ok && v["ok"] == true, "eval-v2 runtime features failed: {v}");

    // Bounded HTable lookup hit vs miss
    assert_eq!(v["probes"]["kv_hit_7"], 99);
    assert_eq!(v["probes"]["kv_hit_15"], 123);
    assert_eq!(v["probes"]["kv_miss"], 0);

    // SOAC scatter accumulated 2 per cell across 5 ticks × 4 cells = 40
    assert_eq!(v["probes"]["scattered_sum"], 40);
    // Inclusive scan of [2, 2, 2, 2] = [2, 4, 6, 8], sum = 20
    assert_eq!(v["probes"]["scan_total"], 20);

    // Active pool (max 4): tick0..tick4 spawns slots 0,1,2,3 (tick4 spawn is no-op at maxCap=4):
    // slot0 gets +5×5=25 -> 35; slot1 gets +5×4=20 -> 30; slot2 gets +5×3=15 -> 25; slot3 gets +5×2=10 -> 20; sum = 110
    assert_eq!(v["probes"]["active_unit_hp"], 110);

    // Non-uniform node beliefs [0, 9, 18, 27] have nonzero sheaf_h1 obstruction across Edge
    assert!(
        v["probes"]["sheaf_obstruction"].as_i64().unwrap() > 0,
        "expected nonzero sheaf_h1: {v}"
    );

    // Clock-crossing `hold` shadow slot captured non-zero cached value on slow ticks
    assert!(
        v["probes"]["hold_sum"].as_i64().unwrap() > 0,
        "expected nonzero hold shadow accumulation: {v}"
    );
}

#[test]
fn phase35_all_seven_importable_std_modules_monomorphize_manifest_and_eval() {
    let root = repo_root();
    let tmp = TempDir::new("std_all7");

    let host_world = r#"import "std/geometry.Wrela" as Geom;
import "std/lattice.Wrela" as Lat;
import "std/physics.Wrela" as Phys;
import "std/cortex.Wrela" as Ctx<Slot>;
import "std/htable.Wrela" as HT<u32, i32>;
import "std/vsa.Wrela" as Vsa;
import "std/observe.Wrela" as Obs;

world StdIntegrationHost {
  index Slot = fin(4);
  index Edge = neighbors(Slot, radius: 1);
  clock fast = @1x;

  field pos[Slot] : vec3<fix16> = 0;
  field vel[Slot] : vec3<fix16> = 1;
  field heat[Slot] : i32 = 16;
  field fiber[Slot] : fiber8<i16> = 0;
  field leech[Slot] : leech24 = 0;
  field hv[Slot] : hv4k = 7;

  dynamics step_all @fast (locality: 1, rewind: none) {
    let ok = ht_put(HT__entries, 42, 777);
    for k: Slot {
      let next_p = Phys__integrate_vec3(pos[k], vel[k]);
      shear pos[k] += vel[k];
      let d = Geom__clamp_sdf(Obs__ray_depth(vec3(0, 0, -512), vec3(0, 0, 256)));
      shear Ctx__activation[k] += Ctx__relu_q15(Ctx__sensory[k] + 100);
      let bound = Vsa__role_bind(hv[k], hv[k]);
      let unb = Vsa__role_unbind(bound, hv[k]);
      let mix = Lat__fiber8_mix(fiber[k], Obs__wht_quantize_fiber(fiber[k], fiber[k]));
      let ld = Lat__leech24_delta(leech[k], Obs__pack_sensory_leech(leech[k], leech[k]));
      shear heat[k] += Lat__leech_parity(Lat__e8_round_lane(to_i32(d)), 0);
    }
    for (u, v): Edge {
      flux heat[u -> v] = Phys__diffuse_flux(prev heat[u], prev heat[v]);
    }
  }

  probe pos_sum_y { reduce(+, 0, for k: Slot => let p = pos[k]; p.y); }
  probe ht_val { ht_get(HT__entries, 42); }
  probe hv_self_hamming { reduce(+, 0, for k: Slot => Vsa__similarity_dist(hv[k], hv[k])); }
  probe room_los { Geom__los_occluded(vec3(0, 0, 0), vec3(0, 0, 256), 512); }
}
"#;
    let host_file = tmp.path.join("std_host.Wrela");
    std::fs::write(&host_file, host_world).unwrap();

    let std_mods = [
        ("std/geometry.Wrela", root.join("cartridges/std/geometry.Wrela")),
        ("std/lattice.Wrela", root.join("cartridges/std/lattice.Wrela")),
        ("std/physics.Wrela", root.join("cartridges/std/physics.Wrela")),
        ("std/cortex.Wrela", root.join("cartridges/std/cortex.Wrela")),
        ("std/htable.Wrela", root.join("cartridges/std/htable.Wrela")),
        ("std/vsa.Wrela", root.join("cartridges/std/vsa.Wrela")),
        ("std/observe.Wrela", root.join("cartridges/std/observe.Wrela")),
    ];

    let mut dep_strings = Vec::new();
    for (k, p) in &std_mods {
        dep_strings.push(format!("{k}={}", p.display()));
    }
    let mut args: Vec<&str> = Vec::new();
    for ds in &dep_strings {
        args.push("--dep");
        args.push(ds.as_str());
    }

    // 1. manifest-v2 succeeds with Codec round-trip across all 7 monomorphized std modules!
    let (ok_m, vm) = run_oracle_json("manifest-v2", &host_file, &args);
    assert!(ok_m && vm["ok"] == true, "std manifest-v2 failed: {vm}");
    assert_eq!(vm["codecRoundtrip"], true);
    assert!(
        vm["manifest"]["observePipes"].as_array().unwrap().len() >= 3,
        "expected ObservePipe descriptors for unit_room, column_grid, canonical_scene: {vm}"
    );

    // 2. eval-v2 executes all 7 std modules honestly + renders exact frame!
    let mut eval_args = args.clone();
    eval_args.extend_from_slice(&["--ticks", "2", "--frame-w", "8", "--frame-h", "8"]);
    let (ok_e, ve) = run_oracle_json("eval-v2", &host_file, &eval_args);
    assert!(ok_e && ve["ok"] == true, "std eval-v2 failed: {ve}");
    assert_eq!(ve["probes"]["pos_sum_y"], 8, "4 slots × 2 ticks × vel=1");
    assert_eq!(ve["probes"]["ht_val"], 777);
    assert_eq!(ve["probes"]["hv_self_hamming"], 0);
    assert_eq!(ve["probes"]["room_los"], true);
    assert_eq!(ve["frame"]["rgbBytes"], 8 * 8 * 3);
}

#[test]
fn phase35_review_round1_regressions() {
    let tmp = TempDir::new("r1_regressions");

    // C1a: Per-cell `hold` inside `forEach`, skipped-clock isolation (`d_slow` before `d_fast`),
    // sequential `for` loops with distinct `hold`s, and `hold` inside `abs(...)` (`call`).
    let hold_src = r#"world HoldRegress {
  index Cell = fin(4);
  clock fast = @1x;
  clock slow = @4x;

  field fa[Cell] : i32 = 10 @fast;
  field fb[Cell] : i32 = 99 @fast;
  field out_slow[Cell] : i32 = 0 @slow;
  field out_fast[Cell] : i32 = 0 @fast;
  field out_abs[Cell] : i32 = 0 @slow;

  dynamics d_init_diff @fast (locality: 0, rewind: none) {
    for c: Cell {
      shear fa[c] += to_i32(c) * 10;
    }
  }

  dynamics d_slow @slow (locality: 0, rewind: none) {
    for c: Cell {
      shear out_slow[c] += hold(fa[c]);
    }
    for c: Cell {
      shear out_abs[c] += abs(hold(fb[c]));
    }
  }

  dynamics d_fast @fast (locality: 0, rewind: none) {
    for c: Cell {
      shear out_fast[c] += hold(fb[c]);
    }
  }

  probe slow_c0 { reduce(+, 0, for c: Cell => if to_i32(c) == 0 { out_slow[c] } else { 0 }); }
  probe slow_c1 { reduce(+, 0, for c: Cell => if to_i32(c) == 1 { out_slow[c] } else { 0 }); }
  probe slow_c2 { reduce(+, 0, for c: Cell => if to_i32(c) == 2 { out_slow[c] } else { 0 }); }
  probe slow_c3 { reduce(+, 0, for c: Cell => if to_i32(c) == 3 { out_slow[c] } else { 0 }); }
  probe abs_sum { reduce(+, 0, for c: Cell => out_abs[c]); }
  probe fast_sum { reduce(+, 0, for c: Cell => out_fast[c]); }
}
"#;
    let hold_file = tmp.path.join("hold_regress.Wrela");
    std::fs::write(&hold_file, hold_src).unwrap();
    let (ok, v) = run_oracle_json("eval-v2", &hold_file, &["--ticks", "5"]);
    assert!(ok && v["ok"] == true, "C1 hold regress failed: {v}");
    // On tick 0, `hold(fa[c])` was seeded from initial `[10, 10, 10, 10]`, then after tick 3
    // `fa` is `[10, 50, 90, 130]`, so on tick 4 `out_slow` becomes `[20, 60, 100, 140]` — STRICTLY distinct per cell!
    assert_eq!(v["probes"]["slow_c0"], 20, "cell 0 hold: {v}");
    assert_eq!(v["probes"]["slow_c1"], 60, "cell 1 hold must NOT copy cell 0: {v}");
    assert_eq!(v["probes"]["slow_c2"], 100, "cell 2 hold: {v}");
    assert_eq!(v["probes"]["slow_c3"], 140, "cell 3 hold: {v}");
    // `abs(hold(fb[c]))` = 99 per cell × 4 cells × 2 slow ticks (tick 0 & tick 4) = 792
    assert_eq!(v["probes"]["abs_sum"], 792, "C1 hold inside call(abs): {v}");
    // `d_fast` runs all 5 ticks reading `hold(fb[c])` = 99 (never aliased to `fa`!) -> 99 * 4 * 5 = 1980
    assert_eq!(v["probes"]["fast_sum"], 1980, "C1 skipped-clock hold isolation: {v}");

    // C2 + M4 + M5 + Minor 10: two's-complement bitwise ops on negatives, arithmetic `>>`,
    // `isqrt` builtin, nullary enum call `Gamma()`, unsigned sat `+|`/`-|`, `fix16`/`q12` multiply.
    let arith_src = r#"world ArithRegress {
  type Tri = enum { Alpha, Beta(i32), Gamma };
  clock fast = @1x;

  step neg_xor_zero() -> i32 { (-5) ^ 0 }
  step neg_xor_inv() -> i32 { ((-5) ^ 3) ^ 3 }
  step neg_and_mask() -> i32 { (-1) & 15 }
  step neg_or_zero() -> i32 { (-5) | 0 }
  step neg_shr() -> i32 { (-1) >> 1 }
  step u8_add_sat(a: u8, b: u8) -> u8 { a +| b }
  step u8_sub_sat(a: u8, b: u8) -> u8 { a -| b }
  step fix16_one_mul(a: fix16, b: fix16) -> fix16 { a * b }
  step q12_one_mul(a: q12, b: q12) -> q12 { a * b }
  step mk_gamma() -> Tri { Gamma() }

  probe p_nx0 { neg_xor_zero(); }
  probe p_nxi { neg_xor_inv(); }
  probe p_nam { neg_and_mask(); }
  probe p_no0 { neg_or_zero(); }
  probe p_shr { neg_shr(); }
  probe p_isqrt { isqrt(9); }
  probe p_u8add { u8_add_sat(250, 20); }
  probe p_u8sub { u8_sub_sat(250, 255); }
  probe p_f16 { fix16_one_mul(256, 256); }
  probe p_q12 { q12_one_mul(4096, 4096); }
  probe p_gamma { mk_gamma(); }
}
"#;
    let arith_file = tmp.path.join("arith_regress.Wrela");
    std::fs::write(&arith_file, arith_src).unwrap();
    let (ok_a, va) = run_oracle_json("eval-v2", &arith_file, &["--ticks", "1"]);
    assert!(ok_a && va["ok"] == true, "C2/M4/M5 arith regress failed: {va}");
    assert_eq!(va["probes"]["p_nx0"], -5);
    assert_eq!(va["probes"]["p_nxi"], -5);
    assert_eq!(va["probes"]["p_nam"], 15);
    assert_eq!(va["probes"]["p_no0"], -5);
    assert_eq!(va["probes"]["p_shr"], -1);
    assert_eq!(va["probes"]["p_isqrt"], 3);
    assert_eq!(va["probes"]["p_u8add"], 255);
    assert_eq!(va["probes"]["p_u8sub"], 0);
    assert_eq!(va["probes"]["p_f16"], 256);
    assert_eq!(va["probes"]["p_q12"], 4096);
    assert_eq!(va["probes"]["p_gamma"]["tag"], 2);

    // M3: `boundary: wrap` on `grid2d(4, 4)` visits all 128 Moore edges (16 × 8), NOT 84!
    let wrap_src = r#"world WrapGrid2D {
  index G = grid2d(4, 4);
  index E = neighbors(G, radius: 1, boundary: wrap);
  clock fast = @1x;
  field deg[G] : i32 = 0;
  dynamics step_e @fast (locality: 1, rewind: none) {
    for (u, v): E {
      shear deg[u] += 1;
    }
  }
  probe total_edges { reduce(+, 0, for g: G => deg[g]); }
}
"#;
    let wrap_file = tmp.path.join("wrap_grid2d.Wrela");
    std::fs::write(&wrap_file, wrap_src).unwrap();
    let (ok_w, vw) = run_oracle_json("eval-v2", &wrap_file, &["--ticks", "1"]);
    assert!(ok_w && vw["ok"] == true, "M3 wrap grid2d failed: {vw}");
    assert_eq!(vw["probes"]["total_edges"], 128, "M3 wrap must visit 16×8=128 edges");

    // M6: `formula_slab` appears in `CartridgeManifest.coldBanks` (and `weights` in SoA columns)!
    let fslab_src = r#"world FormulaSlabWorld {
  clock fast = @1x;
  clock slow = @4x;
  cortex c[active: 1 .. 4] {
    hot_state : 64B;
    weights : int4(32) @fast;
    cold_bank : formula_slab(basis: wht8, meta: tt_rank4, lru: 64KB, delay: 2) @slow;
  }
}
"#;
    let fslab_file = tmp.path.join("fslab.Wrela");
    std::fs::write(&fslab_file, fslab_src).unwrap();
    let (ok_fs, vfs) = run_oracle_json("manifest-v2", &fslab_file, &[]);
    assert!(ok_fs && vfs["ok"] == true, "M6 formula_slab manifest failed: {vfs}");
    assert_eq!(vfs["manifest"]["coldBanks"].as_array().unwrap().len(), 1, "M6 coldBanks must include formula_slab: {vfs}");
    assert_eq!(vfs["manifest"]["coldBanks"][0]["delayTicks"], 2);
    assert!(
        vfs["manifest"]["columns"]
            .as_array()
            .unwrap()
            .iter()
            .any(|c| c["name"] == "cortex.c.weights"),
        "Minor 9 expected cortex.c.weights column: {vfs}"
    );

    // M7 + M8: inactive pool slots filtered in `forEdge` & `sliceAll`, `retire` + `pop` exercised,
    // and `delay(4)` does NOT fire during ticks 0..3!
    let pool_clk_src = r#"world PoolClkRegress {
  pool Unit = active(max: 4);
  index E = neighbors(Unit, radius: 1);
  index One = fin(1);
  clock fast = @1x;
  clock delayed = delay(4);

  entity body[Unit] { val: i32; }
  field edge_hits[One] : i32 = 0;
  field delayed_hits[One] : i32 = 0 @delayed;
  field popped_sum[One] : i32 = 0;
  channel q_out[cap: 4] : i32 @output;
  channel q_in[cap: 4] : i32 @input;

  dynamics d_fast @fast (locality: 1, rewind: none) {
    spawn Unit(1);
    for (u, v): E {
      for o: One { shear edge_hits[o] += 1; }
    }
    push q_out(17);
    pop msg = q_in;
    for o: One { shear popped_sum[o] += msg + 1; }
    for u: Unit {
      retire Unit(u);
    }
  }

  dynamics d_del @delayed (locality: 0, rewind: none) {
    for o: One { shear delayed_hits[o] += 1; }
  }

  probe p_edges { reduce(+, 0, for o: One => edge_hits[o]); }
  probe p_delayed { reduce(+, 0, for o: One => delayed_hits[o]); }
  probe p_popped { reduce(+, 0, for o: One => popped_sum[o]); }
  probe p_active_slice { reduce(+, 0, body[*].val); }
}
"#;
    let pc_file = tmp.path.join("pool_clk.Wrela");
    std::fs::write(&pc_file, pool_clk_src).unwrap();
    let (ok_pc, vpc) = run_oracle_json("eval-v2", &pc_file, &["--ticks", "4"]);
    assert!(ok_pc && vpc["ok"] == true, "M7 pool/clock regress failed: {vpc}");
    // Only 1 unit active at a time before being retired -> 0 active-to-active edges!
    assert_eq!(vpc["probes"]["p_edges"], 0, "M7 inactive pool slots must not enter forEdge: {vpc}");
    // Ticks 0, 1, 2, 3 are all < 4 -> `delay(4)` fires 0 times!
    assert_eq!(vpc["probes"]["p_delayed"], 0, "M7 delay(4) must not fire during ticks 0..3: {vpc}");
    // Popped empty `@input` (0) + 1 across 4 ticks = 4 (and `witness_channel_push_pop_wrap` proves full FIFO push+pop+wrap)!
    assert_eq!(vpc["probes"]["p_popped"], 4, "M8 channel pop on @input must execute cleanly: {vpc}");
}

#[test]
fn phase35_review_round2_regressions() {
    let tmp = TempDir::new("r2_regressions");

    // CRITICAL #1 + MAJOR #4 + MINOR #5:
    // - Negative `sat8`/`sat16`/`sat32`/`sat64` memory readback and bitwise ops (`^`, `~`, `&`, `|`)
    // - Bit-width-aware `popcnt` (`i8`=-1 -> 8, `i16`=-1 -> 16, `i64`=-1 -> 64, `u64` 1<<40 -> 1)
    // - Negative `permute(permute(v, 1), -1) == v`
    // - `fix16` / `q12` saturating add & floor-shift multiply (`ArithMode.fix`)
    let sat_src = r#"world SatBitRegress {
  index One = fin(1);
  index Two = fin(2);
  clock fast = @1x;

  field s8[One]  : sat8  = 0;
  field s16[One] : sat16 = 0;
  field s32[One] : sat32 = 0;
  field s64[One] : sat64 = 0;
  entity ef8[Two] { v: fiber8<sat16>; }
  field f8_d[One] : fiber8<sat16> = 5;
  field hv[One]  : hv4k = 77;
  field hv_rt[One] : hv4k = 0;

  dynamics d_step @fast (locality: 0, rewind: none) {
    for o: One {
      shear s8[o]  += -1;
      shear s16[o] += -5;
      shear s32[o] += -5;
      shear s64[o] += -1;
      shear hv_rt[o] ^= permute(permute(hv[o], 1), -1);
    }
    for t: Two {
      for o: One {
        shear ef8[t].v += if to_i32(t) == 0 { -f8_d[o] } else { f8_d[o] - f8_d[o] };
      }
    }
  }

  step sat32_xor_zero(x: sat32) -> sat32 { x ^ 0 }
  step sat32_not_zero() -> sat32 { ~0 }
  step pop_i8_neg1(x: i8) -> u32 { popcnt(x) }
  step pop_i16_neg1(x: i16) -> u32 { popcnt(x) }
  step pop_i64_neg1(x: i64) -> u32 { popcnt(x) }
  step pop_u64_hi(x: u64) -> u32 { popcnt(x << 40) }
  step fix16_sat_add(a: fix16, b: fix16) -> fix16 { a + b }
  step fix16_neg_mul(a: fix16, b: fix16) -> fix16 { a * b }

  probe p_s8   { reduce(+, 0, for o: One => s8[o]); }
  probe p_s16  { reduce(+, 0, for o: One => s16[o]); }
  probe p_s32  { reduce(+, 0, for o: One => s32[o]); }
  probe p_s64  { reduce(+, 0, for o: One => s64[o]); }
  probe p_f8_h1 { sheaf_h1(ef8[*].v, Two); }
  probe p_sxor { sat32_xor_zero(-5); }
  probe p_snot { sat32_not_zero(); }
  probe p_pi8  { pop_i8_neg1(-1); }
  probe p_pi16 { pop_i16_neg1(-1); }
  probe p_pi64 { pop_i64_neg1(-1); }
  probe p_pu64 { pop_u64_hi(1); }
  probe p_fadd { fix16_sat_add(30000, 10000); }
  probe p_fmul { fix16_neg_mul(-1, 1); }
  probe p_perm_hamm { reduce(+, 0, for o: One => hamming(hv[o], hv_rt[o])); }
}
"#;
    let sat_file = tmp.path.join("sat_bit_regress.Wrela");
    std::fs::write(&sat_file, sat_src).unwrap();
    let (ok_s, vs) = run_oracle_json("eval-v2", &sat_file, &["--ticks", "1"]);
    assert!(ok_s && vs["ok"] == true, "C1/M4/M5 sat_bit regress failed: {vs}");
    assert_eq!(vs["probes"]["p_s8"], -1, "sat8 negative readback corrupted: {vs}");
    assert_eq!(vs["probes"]["p_s16"], -5, "sat16 negative readback corrupted: {vs}");
    assert_eq!(vs["probes"]["p_s32"], -5, "sat32 negative readback corrupted: {vs}");
    assert_eq!(vs["probes"]["p_s64"], -1, "sat64 negative readback corrupted: {vs}");
    assert_eq!(vs["probes"]["p_f8_h1"], 80, "fiber8<sat16> negative readback corrupted (expected 2*8*5=80): {vs}");
    assert_eq!(vs["probes"]["p_sxor"], -5, "sat32 XOR corrupted negative: {vs}");
    assert_eq!(vs["probes"]["p_snot"], -1, "sat32 ~0 corrupted: {vs}");
    assert_eq!(vs["probes"]["p_pi8"], 8, "popcnt(i8 -1) must be 8: {vs}");
    assert_eq!(vs["probes"]["p_pi16"], 16, "popcnt(i16 -1) must be 16: {vs}");
    assert_eq!(vs["probes"]["p_pi64"], 64, "popcnt(i64 -1) must be 64: {vs}");
    assert_eq!(vs["probes"]["p_pu64"], 1, "popcnt(1u64 << 40) must be 1: {vs}");
    assert_eq!(vs["probes"]["p_fadd"], 32767, "fix16 + must saturate: {vs}");
    assert_eq!(vs["probes"]["p_fmul"], -1, "fix16 (-1)*1 must match ArithMode.fix floor-shift (>>> 8): {vs}");
    assert_eq!(vs["probes"]["p_perm_hamm"], 0, "permute(permute(v,1),-1) must equal v: {vs}");

    // MAJOR #2a + #2b:
    // - Multi-instantiated module with `hold(...)` must NEVER alias slots across instances A and B!
    // - `let k = c; let off = 100; shear out[c] += hold(fa[k] + off);` must propagate locals into hold refresh!
    let mod_src = r#"module HoldMod<index D> {
  clock fast = @1x;
  clock slow = @4x;

  field src[D] : i32 = 10 @fast;
  field dst[D] : i32 = 0 @slow;

  dynamics d_inc @fast (locality: 0, rewind: none) {
    for c: D {
      shear src[c] += to_i32(c) + 1;
    }
  }

  dynamics d_sample @slow (locality: 0, rewind: none) {
    for c: D {
      let k = c;
      let off = 100;
      shear dst[c] += hold(src[k] + off);
    }
  }

  probe sum_dst { reduce(+, 0, for c: D => dst[c]); }
}
"#;
    let mod_file = tmp.path.join("hold_mod.Wrela");
    std::fs::write(&mod_file, mod_src).unwrap();
    let multi_src = r#"import "hold_mod.Wrela" as InstA<DomA>;
import "hold_mod.Wrela" as InstB<DomB>;

world MultiHoldRegress {
  index DomA = fin(2);
  index DomB = fin(4);
}
"#;
    let multi_file = tmp.path.join("multi_hold.Wrela");
    std::fs::write(&multi_file, multi_src).unwrap();
    let inc_arg = format!("hold_mod.Wrela={}", mod_file.display());
    let (ok_m, vm) = run_oracle_json("eval-v2", &multi_file, &["--dep", &inc_arg, "--ticks", "5"]);
    assert!(ok_m && vm["ok"] == true, "M2 multi-hold regress failed: {vm}");
    // For DomA = fin(2):
    //   tick 0: hold seeded with src_init + off = 10 + 100 = 110 per cell -> sum = 220
    //   after tick 3 (4 fast ticks): src[c] = 10 + 4*(c+1) = [14, 18]
    //   hold refreshed with src[c] + 100 = [114, 118] -> sum = 232
    //   tick 4: dst sum = 220 + 232 = 452!
    // For DomB = fin(4):
    //   tick 0: hold seeded with 110 per cell -> sum = 440
    //   after tick 3: src[c] = [14, 18, 22, 26]
    //   hold refreshed with src[c] + 100 = [114, 118, 122, 126] -> sum = 480
    //   tick 4: dst sum = 440 + 480 = 920! (If InstB aliased InstA's card=2 slot, cells 2,3 would wrap to 114,118 -> 904!)
    assert_eq!(vm["probes"]["InstA__sum_dst"], 452, "InstA hold aliased or dropped let bindings: {vm}");
    assert_eq!(vm["probes"]["InstB__sum_dst"], 920, "InstB hold aliased with InstA or dropped let bindings: {vm}");

    // MAJOR #3 + MINOR #6 + MINOR #7:
    // - `sheaf_h1` on a pool (with only 2 of 4 slots spawned -> inactive slots 2,3 ignored!)
    // - `sheaf_h1` on a base topology domain `Base` (non-edge!)
    // - `when(slow)` clock firing identically to `@4x`
    // - `ColManifest.elemMult` emitted in manifest JSON for packed `enum.__payload`!
    let sheaf_src = r#"world SheafPoolRegress {
  type Msg = enum { None, Big(vec3<i32>) };
  pool Unit = active(max: 4);
  index Edge = neighbors(Unit, radius: 1);
  index Base = fin(3);
  index One = fin(1);
  clock fast = @1x;
  clock slow = @4x;
  clock mirror_slow = when(slow);

  entity body[Unit] { belief: i32; }
  entity node[Base] { belief: i32; }
  field payload_f[One] : Msg = 0;
  field mirror_hits[One] : i32 = 0 @mirror_slow;

  dynamics d_setup @fast (locality: 0, rewind: none) {
    spawn Unit(0);
    spawn Unit(0);
    for u: Unit {
      shear body[u].belief += (to_i32(u) + 1) * 10;
    }
    for b: Base {
      shear node[b].belief += to_i32(b) * 5;
    }
  }

  dynamics d_mirror @mirror_slow (locality: 0, rewind: none) {
    for o: One { shear mirror_hits[o] += 1; }
  }

  probe p_pool_h1 { sheaf_h1(body[*].belief, Edge); }
  probe p_base_h1 { sheaf_h1(node[*].belief, Base); }
  probe p_mirror  { reduce(+, 0, for o: One => mirror_hits[o]); }
}
"#;
    let sheaf_file = tmp.path.join("sheaf_pool.Wrela");
    std::fs::write(&sheaf_file, sheaf_src).unwrap();
    let (ok_sh, vsh) = run_oracle_json("eval-v2", &sheaf_file, &["--ticks", "1"]);
    assert!(ok_sh && vsh["ok"] == true, "M3/M6 sheaf/when regress failed: {vsh}");
    // Only slots 0 (belief=10) and 1 (belief=20) are active -> edges (0,1) and (1,0) each contribute 10 -> total 20!
    // (If inactive slot 2 with belief=0 were included, edge (1,2)+(2,1) would add 40 -> 60!)
    assert_eq!(vsh["probes"]["p_pool_h1"], 20, "M3 pool sheaf_h1 must ignore inactive slots: {vsh}");
    // Base topology `fin(3)` with node beliefs [0, 5, 10]: radius-1 edges (0,1),(1,0),(1,2),(2,1) -> 5+5+5+5 = 20!
    assert_eq!(vsh["probes"]["p_base_h1"], 20, "M3 base topology sheaf_h1 must not silently return 0: {vsh}");
    // Tick 0: `@4x` fires once -> `when(slow)` fires once!
    assert_eq!(vsh["probes"]["p_mirror"], 1, "M6 when(clock) must follow referenced clock: {vsh}");
    // Run 5 ticks: `@4x` fires on ticks 0 and 4 -> `when(slow)` fires 2 times!
    let (ok_sh5, vsh5) = run_oracle_json("eval-v2", &sheaf_file, &["--ticks", "5"]);
    assert!(ok_sh5 && vsh5["ok"] == true);
    assert_eq!(vsh5["probes"]["p_mirror"], 2, "M6 when(clock) over 5 ticks must be 2: {vsh5}");

    // Minor #7: `manifest-v2` emits `elemMult = 12` for `field.payload_f.__payload` (`vec3<i32>` = 12 B)!
    let (ok_mf, vmf) = run_oracle_json("manifest-v2", &sheaf_file, &[]);
    assert!(ok_mf && vmf["ok"] == true, "M7 manifest failed: {vmf}");
    let pay_col = vmf["manifest"]["columns"]
        .as_array()
        .unwrap()
        .iter()
        .find(|c| c["name"] == "field.payload_f.__payload")
        .expect("expected field.payload_f.__payload column");
    assert_eq!(pay_col["elemMult"], 12, "Minor 7 expected elemMult=12 on enum.__payload: {pay_col}");

    // Round 3 surgical regressions:
    // - `fiber8<i16> >> 1` shifts all 8 lanes (does NOT collapse to scalar 0)
    // - `sheaf_h1` over pool-indexed `for u: Unit => belief[u]` ignores retired slot 1 (returns 0, NOT 180)
    // - unary `-128 : sat8 == -128` (exact MIN_INT, NOT -127)
    // - `field f : fiber8<sat8> = 200` clamps initializer to 127 (NOT -56)
    let r3_src = r#"world R3Regress {
  index One = fin(1);
  index Two = fin(2);
  pool Unit = active(max: 4);
  index Edge = neighbors(Unit, radius: 1);
  clock fast = @1x;

  field f8[One] : fiber8<i16> = 16;
  entity ef8[Two] { v: fiber8<i16>; }
  field belief[Unit] : i32 = 0;
  entity body[Unit] { belief: i32; }
  field ret_idx[One] : idx<Unit> = 1;
  field clamped_f8[One] : fiber8<sat8> = 200;
  entity ef8_c[Two] { v: fiber8<sat8>; }

  step sat8_min() -> sat8 { -128 }

  dynamics d_step @fast (locality: 0, rewind: none) {
    for t: Two {
      for o: One {
        shear ef8[t].v += if to_i32(t) == 0 { f8[o] >> 1 } else { f8[o] - f8[o] };
        shear ef8_c[t].v += if to_i32(t) == 0 { clamped_f8[o] } else { clamped_f8[o] - clamped_f8[o] };
      }
    }
    spawn Unit(0); spawn Unit(0); spawn Unit(0);
    for u: Unit {
      shear belief[u] += if to_i32(u) == 0 { 10 } else { if to_i32(u) == 2 { 100 } else { 0 } };
      shear body[u].belief += if to_i32(u) == 0 { 10 } else { if to_i32(u) == 2 { 100 } else { 0 } };
    }
    for o: One {
      let r = ret_idx[o];
      retire Unit(r);
    }
  }

  probe p_f8_shr_h1       { sheaf_h1(ef8[*].v, Two); }
  probe p_f8_clamp_h1     { sheaf_h1(ef8_c[*].v, Two); }
  probe p_h1_entity_slice { sheaf_h1(body[*].belief, Edge); }
  probe p_h1_field_for    { sheaf_h1(for u: Unit => belief[u], Edge); }
  probe p_h1_entity_for   { sheaf_h1(for u: Unit => body[u].belief, Edge); }
  probe p_sat8_min        { sat8_min(); }
}
"#;
    let r3_file = tmp.path.join("r3_regress.Wrela");
    std::fs::write(&r3_file, r3_src).unwrap();
    let (ok_r3, vr3) = run_oracle_json("eval-v2", &r3_file, &["--ticks", "1"]);
    assert!(ok_r3 && vr3["ok"] == true, "R3 regress failed: {vr3}");
    assert_eq!(vr3["probes"]["p_f8_shr_h1"], 128, "fiber8 >> 1 must shift all 8 lanes (2*8*8=128): {vr3}");
    assert_eq!(vr3["probes"]["p_f8_clamp_h1"], 2032, "fiber8<sat8> init=200 must clamp to 127 (2*8*127=2032): {vr3}");
    assert_eq!(vr3["probes"]["p_h1_entity_slice"], 0, "pool entity slice sheaf_h1 must be 0: {vr3}");
    assert_eq!(vr3["probes"]["p_h1_field_for"], 0, "pool field forExpr sheaf_h1 must be 0: {vr3}");
    assert_eq!(vr3["probes"]["p_h1_entity_for"], 0, "pool entity forExpr sheaf_h1 must be 0: {vr3}");
    assert_eq!(vr3["probes"]["p_sat8_min"], -128, "-128 : sat8 must equal -128: {vr3}");
}
