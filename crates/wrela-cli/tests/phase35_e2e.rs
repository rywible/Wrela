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
    let ok = ht_put(HT__store, 42, 777);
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
  probe ht_val { ht_get(HT__store, 42); }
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
