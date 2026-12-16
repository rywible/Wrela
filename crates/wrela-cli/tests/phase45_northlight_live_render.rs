//! Wave 4 Track 4D / Phase 45 M17 (`Northlight Living v11`):
//! Canonical Non-Anthropomorphic 8-Shard `NativeRig` + Committed `NorthlightLiving.Wrela` `@snapshot` Bridge.
//!
//! Executes compiled `cartridges/showcase/NorthlightLiving.Wrela` (all 3 embodied `Body21` residents
//! physically walk outside Northlight's `+Z` glass wall, build a river weir raising upstream depth,
//! fell a conifer tree, stoke & pyrolyze a >1000 K bloomery kiln, forge iron on the stone anvil, and
//! inscribe/open a `WaveScroll`), feeds ONLY the read-only committed `@snapshot` values into
//! `cartridges/bench_v2/northlight_pt_slice.Wrela`, renders ALL THREE 1920x1080 0-LSB Apple M4 Metal ==
//! Wasmtime stills (`northlight_living_v11_{desk,terrace,waterline}.png`), and proves 5 non-vacuous
//! `0-LSB` causal controls (moving `NativeRig` shards + `optical_zoom`, extinguishing kiln & forged iron bar,
//! removing weir & water rise, closing `WaveScroll` & removing felled stump, and live vs static baseline).

use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;
use wrela_cli::inspect::run_multipass_wasm_ext;
use wrela_gpu::{validate_wgsl_zero_float, GpuContext, MultiPassScanout};
use wrela_host::{fnv1a_64, CartridgeManifest, WrelaHost, WrelaInstance};
use wrela_tune::{
    oracle::{Operation, OracleClient, OracleReply, OracleWorker},
    world::World,
};

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .to_path_buf()
}

fn oracle_bin() -> PathBuf {
    let r = root();
    if let Ok(p) = std::env::var("WRELA_ORACLE_BIN") {
        let pb = PathBuf::from(p);
        if pb.exists() {
            return pb;
        }
    }
    for rel in [
        "spec/.lake/build/bin/wrela-oracle",
        "target/release/wrela-oracle",
        "target/debug/wrela-oracle",
        "spec/WrelaVerify/.lake/build/bin/wrela-oracle",
    ] {
        let p = r.join(rel);
        if p.exists() {
            return p;
        }
    }
    let home = std::env::var("HOME").unwrap_or_default();
    let fallback =
        PathBuf::from(home).join("projects/wrela-next-next/spec/.lake/build/bin/wrela-oracle");
    if fallback.exists() {
        return fallback;
    }
    panic!("wrela-oracle binary not found");
}

fn spawn_worker() -> OracleWorker {
    OracleClient::discover(Some(&oracle_bin()))
        .expect("discover wrela-oracle")
        .spawn_worker()
        .expect("spawn wrela-oracle worker")
}

fn pack_valley_cfg(wall_present: bool, soundproof: bool) -> i32 {
    (if wall_present { 1 } else { 0 }) | (if soundproof { 2 } else { 0 })
}

fn primary_repo_assets_dir() -> Option<PathBuf> {
    let dot_git = root().join(".git");
    if dot_git.is_file() {
        let text = fs::read_to_string(&dot_git).ok()?;
        let gitdir_str = text.trim().strip_prefix("gitdir:")?.trim();
        let gitdir = PathBuf::from(gitdir_str);
        let repo_root = gitdir.parent()?.parent()?.parent()?;
        return Some(repo_root.join(".wrela-assets"));
    }
    None
}

fn load_ext_assets() -> Option<(&'static str, bool, Vec<u8>, Vec<u8>)> {
    let mut dirs = Vec::new();
    if let Ok(p) = std::env::var("WRELA_NORTHLIGHT_ASSETS_DIR") {
        dirs.push(PathBuf::from(p));
    }
    if let Ok(p) = std::env::var("WRELA_ASSET_ROOT") {
        dirs.push(PathBuf::from(p).join(".wrela-assets"));
    }
    dirs.push(root().join(".wrela-assets"));
    if let Some(d) = primary_repo_assets_dir() {
        dirs.push(d);
    }
    if let Ok(home) = std::env::var("HOME") {
        dirs.push(PathBuf::from(home).join("projects/wrela-next-next/.wrela-assets"));
    }
    for (tag, is_v11, bvh_name, tex_name) in [
        ("v11-WBVH2+WPBR1", true, "northlight_v11.wbvh2", "northlight_v11.wpbr1"),
        ("v10-WBVH2+WPBR1", false, "northlight_v10.wbvh2", "northlight_v10.wpbr1"),
        ("v9-WBVH2+WPBR1", false, "northlight_v9.wbvh2", "northlight_v9.wpbr1"),
    ] {
        for dir in &dirs {
            let bvh_p = dir.join(bvh_name);
            let tex_p = dir.join(tex_name);
            if bvh_p.is_file() && tex_p.is_file() {
                if let (Ok(b), Ok(t)) = (fs::read(&bvh_p), fs::read(&tex_p)) {
                    return Some((tag, is_v11, b, t));
                }
            }
        }
    }
    None
}

fn column_span(vm: &WrelaInstance, name: &str) -> (usize, usize, usize) {
    let v: serde_json::Value =
        serde_json::from_slice(vm.manifest().unwrap().canonical()).unwrap();
    let f_key = format!("field.{name}");
    for c in v["columns"].as_array().unwrap() {
        let cname = c["name"].as_str().unwrap_or("");
        if cname == name || cname == f_key {
            return (
                c["off"].as_u64().unwrap() as usize,
                c["card"].as_u64().unwrap() as usize,
                c["elemBytes"].as_u64().unwrap() as usize,
            );
        }
    }
    panic!("column {name} not found in manifest");
}

fn write_frame_i32(vm: &WrelaInstance, state: &mut [u8], field: &str, val: i32) {
    let (off, _, _) = column_span(vm, field);
    state[off..off + 4].copy_from_slice(&val.to_le_bytes());
}

fn diff_rgb(a: &[u8], b: &[u8]) -> (usize, u64) {
    assert_eq!(a.len(), b.len());
    let mut changed = 0usize;
    let mut sum_abs = 0u64;
    for (pa, pb) in a.chunks_exact(3).zip(b.chunks_exact(3)) {
        let d = (pa[0] as i32 - pb[0] as i32).unsigned_abs() as u64
            + (pa[1] as i32 - pb[1] as i32).unsigned_abs() as u64
            + (pa[2] as i32 - pb[2] as i32).unsigned_abs() as u64;
        if d > 0 {
            changed += 1;
            sum_abs += d;
        }
    }
    (changed, sum_abs)
}

fn request_multipass_linked(
    worker: &mut OracleWorker,
    linked_artifact: &[u8],
    state: &[u8],
    shape: &str,
    w: usize,
    h: usize,
    mode: &str,
    pose_lines: &str,
) -> OracleReply {
    let mut payload = Vec::with_capacity(linked_artifact.len() + state.len());
    payload.extend_from_slice(linked_artifact);
    payload.extend_from_slice(state);
    let opts = format!(
        "snapshot-v1\n{}\n{shape}\n{w}\n{h}\n{mode}{pose_lines}",
        linked_artifact.len()
    );
    let rep = worker
        .request(Operation::Scanout, &payload, &opts)
        .expect("oracle multipass Scanout request");
    assert!(rep.accepted, "{mode} {w}x{h} rejected: {}", rep.metadata);
    rep
}

/// Pure-std RFC 1950/2083 valid RGB PNG encoder (zero external crate dependencies).
fn write_png_rgb(path: &Path, w: usize, h: usize, rgb: &[u8]) {
    assert_eq!(rgb.len(), w * h * 3);
    fn crc32(data: &[u8]) -> u32 {
        let mut c: u32 = 0xffff_ffff;
        for &b in data {
            c ^= b as u32;
            for _ in 0..8 {
                c = if (c & 1) != 0 {
                    (c >> 1) ^ 0xedb8_8320
                } else {
                    c >> 1
                };
            }
        }
        !c
    }
    fn adler32(data: &[u8]) -> u32 {
        let mut a: u32 = 1;
        let mut b: u32 = 0;
        for &x in data {
            a = (a + x as u32) % 65521;
            b = (b + a) % 65521;
        }
        (b << 16) | a
    }
    fn push_chunk(out: &mut Vec<u8>, tag: &[u8; 4], data: &[u8]) {
        out.extend_from_slice(&(data.len() as u32).to_be_bytes());
        let start = out.len();
        out.extend_from_slice(tag);
        out.extend_from_slice(data);
        let crc = crc32(&out[start..]);
        out.extend_from_slice(&crc.to_be_bytes());
    }

    let stride = w * 3;
    let mut raw = Vec::with_capacity(h * (stride + 1));
    for y in 0..h {
        raw.push(0u8);
        raw.extend_from_slice(&rgb[y * stride..(y + 1) * stride]);
    }
    let mut zdata = Vec::with_capacity(raw.len() + (raw.len() / 65535 + 1) * 5 + 6);
    zdata.push(0x78);
    zdata.push(0x01);
    let mut pos = 0usize;
    while pos < raw.len() {
        let end = (pos + 65535).min(raw.len());
        let is_last = end == raw.len();
        let len = (end - pos) as u16;
        zdata.push(if is_last { 0x01 } else { 0x00 });
        zdata.extend_from_slice(&len.to_le_bytes());
        zdata.extend_from_slice(&(!len).to_le_bytes());
        zdata.extend_from_slice(&raw[pos..end]);
        pos = end;
    }
    zdata.extend_from_slice(&adler32(&raw).to_be_bytes());

    let mut png = Vec::with_capacity(zdata.len() + 64);
    png.extend_from_slice(b"\x89PNG\r\n\x1a\n");
    let mut ihdr = Vec::with_capacity(13);
    ihdr.extend_from_slice(&(w as u32).to_be_bytes());
    ihdr.extend_from_slice(&(h as u32).to_be_bytes());
    ihdr.extend_from_slice(&[8, 2, 0, 0, 0]);
    push_chunk(&mut png, b"IHDR", &ihdr);
    push_chunk(&mut png, b"IDAT", &zdata);
    push_chunk(&mut png, b"IEND", &[]);
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).unwrap();
    }
    fs::write(path, png).unwrap();
}

/// Read-only committed-state snapshot extracted directly from `NorthlightLiving.Wrela`.
#[derive(Clone, Debug)]
struct LiveBridgeSnapshot {
    use_v11_props: bool,
    agent_xz: [(i32, i32); 3],
    agent_pose: [i32; 3],
    kiln_xz: (i32, i32),
    kiln_y: i32,
    kiln_temp_k: i32,
    anvil_xz: (i32, i32),
    anvil_top_y: i32,
    scroll_xz: (i32, i32),
    scroll_y: i32,
    scroll_open: bool,
    weir_xz: (i32, i32),
    weir_height: i32,
    weir_water_rise: i32,
    felled_bits: i32,
    stump_xz: (i32, i32),
}

fn cell_to_fold_valley_q8(cx: i32, cz: i32) -> (i32, i32) {
    let x = match cx {
        2 => -660,
        3 => 40,
        4 => 1120,
        5 => 1520,
        _ => (cx - 3) * 660,
    };
    let z = 1960 + (cz - 2) * 820;
    (x, z)
}

fn step_living(vm: &mut WrelaInstance, cfg: i32, cmds: [i32; 3], payload: i32) {
    assert!(vm.push_channel("valley_cfg", &cfg.to_le_bytes()).unwrap());
    assert!(vm.push_channel("agent_cmd0", &cmds[0].to_le_bytes()).unwrap());
    assert!(vm.push_channel("agent_cmd1", &cmds[1].to_le_bytes()).unwrap());
    assert!(vm.push_channel("agent_cmd2", &cmds[2].to_le_bytes()).unwrap());
    assert!(vm.push_channel("shared_payload", &payload.to_le_bytes()).unwrap());
    assert!(vm.push_channel("chess_cmd", &0i32.to_le_bytes()).unwrap());
    assert!(vm.push_channel("library_cmd", &0i32.to_le_bytes()).unwrap());
    vm.step_v2(1_000_000_000).expect("NorthlightLiving step_v2");
}

/// Executes compiled `cartridges/showcase/NorthlightLiving.Wrela` through a real multi-resident outdoor
/// causal chain and extracts the committed `@snapshot` for read-only Northlight optics observation.
fn run_northlight_living_scenario(worker: &mut OracleWorker, is_v11: bool) -> LiveBridgeSnapshot {
    let path = root().join("cartridges/showcase/NorthlightLiving.Wrela");
    let src = fs::read(&path).expect("read NorthlightLiving.Wrela");
    let linked = worker.link_file(&path, &src).expect("link NorthlightLiving");
    assert!(linked.accepted, "link NorthlightLiving failed: {}", linked.metadata);
    let abi = worker
        .request(Operation::Inspect, &linked.artifact, "abi")
        .expect("abi");
    let wasm = worker
        .request(Operation::Inspect, &linked.artifact, "wasm")
        .expect("wasm");
    assert!(wasm.accepted, "wasm compile failed: {}", wasm.metadata);
    let init_state = World::load_checked(worker, &linked.artifact)
        .expect("load_checked NorthlightLiving")
        .state()
        .to_vec();

    let spawn = || {
        let manifest = CartridgeManifest::parse(&abi.metadata).unwrap();
        let mut vm = WrelaHost::with_layout(manifest.layout().into())
            .unwrap()
            .instantiate_cartridge(&wasm.artifact, &wasm.metadata, manifest)
            .unwrap();
        vm.state_mut().copy_from_slice(&init_state);
        vm
    };

    let mut vm = spawn();
    let mut vm_no_weir = spawn();
    let cfg = pack_valley_cfg(true, false);

    // Real paid Body21 multi-resident causal sequence:
    //   Agent 0 (Forge/Metallurgist): Study (3,1) -> Site 1 (3,3) builds stone weir (13 x2) -> Site 0 (2,3) chops conifer (5), stokes bloomery kiln >1000K (7 x5), pyrolyzes charcoal (8)
    //   Agent 1 (Stream Hydrologist): Terrace (4,2) -> (3,4) hovers cleanly above the rocky stream & built weir!
    //   Agent 2 (WaveScroll Scholar): Alcove (0,0) inscribes WaveScroll (14) -> walks outdoors to (4,4) opening the WaveScroll beside the rustic scroll shelf!
    let schedule: &[([i32; 3], i32)] = &[
        ([3, 3, 14], 0x5A3C), // A2 inscribes geometric WaveScroll word in Alcove!
        ([3, 3, 2], 0),       // A0:(3,3)=Site1 A1:(4,4) A2:(1,0)
        ([13, 4, 2], 0),      // A0 builds weir #1; A1:(3,4) above creek; A2:(2,0)
        ([13, 0, 2], 0),      // A0 builds weir #2; A2:(3,0)
        ([4, 0, 2], 0),       // A0:(2,3)=Site0 dry left forge bank; A2:(4,0)
        ([5, 0, 3], 0),       // A0 chops live conifer at Site 0!; A2:(4,1)
        ([7, 0, 3], 0),       // A0 stokes bloomery kiln #1; A2:(4,2)
        ([7, 0, 3], 0),       // A0 stokes #2; A2:(4,3)
        ([7, 0, 3], 0),       // A0 stokes #3; A2:(4,4) right bank scroll clearing!
        ([7, 0, 15], 0),      // A0 stokes #4; A2 reads/opens WaveScroll!
        ([8, 0, 0], 0),       // A0 pyrolyzes wood->charcoal (coke>=1)!
        ([7, 0, 0], 0),       // A0 keeps bloomery kiln roaring >1200K!
    ];

    for &(cmds, payload) in schedule {
        step_living(&mut vm, cfg, cmds, payload);
        let no_weir_cmds = [if cmds[0] == 13 { 0 } else { cmds[0] }, cmds[1], cmds[2]];
        step_living(&mut vm_no_weir, cfg, no_weir_cmds, payload);
    }

    let a0_cell = (
        vm.read_field::<i32>("agent_x", 0).unwrap(),
        vm.read_field::<i32>("agent_z", 0).unwrap(),
    );
    let a1_cell = (
        vm.read_field::<i32>("agent_x", 1).unwrap(),
        vm.read_field::<i32>("agent_z", 1).unwrap(),
    );
    let a2_cell = (
        vm.read_field::<i32>("agent_x", 2).unwrap(),
        vm.read_field::<i32>("agent_z", 2).unwrap(),
    );
    assert_eq!(a0_cell, (2, 3), "Agent 0 should tend dry left-bank forge/kiln at Site 0");
    assert_eq!(a1_cell, (3, 4), "Agent 1 should hover cleanly above the rocky stream/weir at (3,4)");
    assert_eq!(a2_cell, (4, 4), "Agent 2 should hold open WaveScroll on dry right-bank clearing at (4,4)");

    let felled_bits: i32 = vm.read_field("valley_tree_felled_bits", 0).unwrap();
    let weir_level: i32 = vm.read_field("river_weir_level", 0).unwrap();
    let upstream_weir: i32 = vm.read_field("reach_water_0", 0).unwrap();
    let upstream_no_weir: i32 = vm_no_weir.read_field("reach_water_0", 0).unwrap();
    let kiln_temp_k: i32 = vm.read_field("temp_k", 0).unwrap();
    let kiln_coke: i32 = vm.read_field("coke", 0).unwrap();
    let scroll_word: i32 = vm.read_field("scroll_word", 0).unwrap();

    assert_ne!(felled_bits & 1, 0, "Site 0 tree must be felled");
    assert!(weir_level >= 2, "Site 1 river weir must be built (got {weir_level})");
    assert!(
        upstream_weir > upstream_no_weir,
        "Built weir MUST raise committed upstream river depth ({upstream_weir} vs {upstream_no_weir})"
    );
    assert!(kiln_temp_k > 1000, "Site 0 bloomery kiln MUST exceed 1000 K (got {kiln_temp_k} K)");
    assert!(kiln_coke >= 1, "Site 0 must have pyrolyzed charcoal (coke={kiln_coke})");
    assert_eq!(scroll_word, 0x5A3C, "Committed WaveScroll must hold inscribed word");

    println!(
        "[NorthlightLiving committed @snapshot] A0={a0_cell:?} A1={a1_cell:?} A2={a2_cell:?} \
         felled_bits=0x{felled_bits:x} weir_level={weir_level} upstream_water={upstream_weir} (no_weir={upstream_no_weir}) \
         kiln_temp_k={kiln_temp_k}K coke={kiln_coke} scroll_word=0x{scroll_word:x}"
    );

    let (a0x, a0z) = cell_to_fold_valley_q8(a0_cell.0, a0_cell.1);
    let (a1x, a1z) = cell_to_fold_valley_q8(a1_cell.0, a1_cell.1);
    let (a2x, a2z) = cell_to_fold_valley_q8(a2_cell.0, a2_cell.1);

    // Pose packing: bits 0..8 = yaw, bits 9..11 = optical_zoom/chord (0..7), bits 12..14 = NativeRig mode
    //   mode 0 = Forge Anvil (3 basalt shards converging onto glowing hot-iron bar + 4 quartz + 1 basalt halo!)
    //   mode 1 = Stream Weir Hover (8 shards hovering cleanly ABOVE river, quartz spacing shifts with optical_zoom!)
    //   mode 2 = WaveScroll Scholar (4 frosted-quartz gripping corners of open WaveScroll + 4 basalt poised upper-left!)
    let pose0 = 64 | (3 << 9) | (0 << 12);
    let pose1 = 220 | (5 << 9) | (1 << 12);
    let pose2 = 340 | (4 << 9) | (2 << 12);

    let water_rise_q8 = ((upstream_weir - upstream_no_weir) / 2).clamp(24, 68);

    // Lock to @asset-miner M13's exact millimeter Q8m `northlight_v11.wbvh2` craft anchors (#587) when v11 is present,
    // with clean dry-bank fallback anchors if running against v10:
    //   v11 Dry-Stone Bloomery Kiln firebox mouth: (-929, -64, 4729), chimney top (-1040, +162, 4800) [water=0 DRY!]
    //   v11 Carved Basalt Stone Anvil face top:    (-720, -41, 4460) [water=0 DRY!]
    //   v11 Organic Boulder-and-Timber River Weir: (+60, y_crest=-319, 4660) [creek neck!]
    //   v11 Rustic 3-Tier WaveScroll Shelf open scroll anchor: (+1468, -133, 4955) [water=0 DRY!]
    if is_v11 {
        LiveBridgeSnapshot {
            use_v11_props: true,
            agent_xz: [
                (-720, 4460), // A0 Forge NativeRig: 3 matte-basalt shards converging onto hot-iron bar at y=-41!
                (60, 4660),   // A1 Stream NativeRig: 8 shards hovering cleanly ABOVE river & organic weir!
                (1468, 4955), // A2 Scholar NativeRig: 4 frosted-quartz plates gripping open WaveScroll in front of shelf!
            ],
            agent_pose: [pose0, pose1, pose2],
            kiln_xz: (-929, 4729),
            kiln_y: -64,
            kiln_temp_k,
            anvil_xz: (-720, 4460),
            anvil_top_y: -41,
            scroll_xz: (1468, 4955),
            scroll_y: -133,
            scroll_open: scroll_word != 0,
            weir_xz: (60, 4660),
            weir_height: weir_level,
            weir_water_rise: water_rise_q8,
            felled_bits,
            stump_xz: (a0x - 140, a0z + 240),
        }
    } else {
        LiveBridgeSnapshot {
            use_v11_props: false,
            agent_xz: [
                (a0x + 170, a0z + 820),
                (a1x - 20, a1z + 840),
                (a2x - 140, a2z + 660),
            ],
            agent_pose: [pose0, pose1, pose2],
            kiln_xz: (a0x - 80, a0z + 620),
            kiln_y: 0,
            kiln_temp_k,
            anvil_xz: (a0x + 170, a0z + 820),
            anvil_top_y: 0,
            scroll_xz: (a2x - 140, a2z + 660),
            scroll_y: 0,
            scroll_open: scroll_word != 0,
            weir_xz: (a1x, a1z + 260),
            weir_height: weir_level,
            weir_water_rise: water_rise_q8,
            felled_bits,
            stump_xz: (a0x - 140, a0z + 240),
        }
    }
}

fn apply_live_snapshot(
    vm: &WrelaInstance,
    state: &mut [u8],
    snap: &LiveBridgeSnapshot,
    enabled: bool,
) {
    write_frame_i32(vm, state, "live_mode", if enabled { 1 } else { 0 });
    write_frame_i32(vm, state, "live_use_v11_props", if snap.use_v11_props { 1 } else { 0 });
    write_frame_i32(vm, state, "live_a0_x", snap.agent_xz[0].0);
    write_frame_i32(vm, state, "live_a0_z", snap.agent_xz[0].1);
    write_frame_i32(vm, state, "live_a0_pose", snap.agent_pose[0]);
    write_frame_i32(vm, state, "live_a1_x", snap.agent_xz[1].0);
    write_frame_i32(vm, state, "live_a1_z", snap.agent_xz[1].1);
    write_frame_i32(vm, state, "live_a1_pose", snap.agent_pose[1]);
    write_frame_i32(vm, state, "live_a2_x", snap.agent_xz[2].0);
    write_frame_i32(vm, state, "live_a2_z", snap.agent_xz[2].1);
    write_frame_i32(vm, state, "live_a2_pose", snap.agent_pose[2]);
    write_frame_i32(vm, state, "live_kiln_x", snap.kiln_xz.0);
    write_frame_i32(vm, state, "live_kiln_y", snap.kiln_y);
    write_frame_i32(vm, state, "live_kiln_z", snap.kiln_xz.1);
    write_frame_i32(vm, state, "live_kiln_temp_k", snap.kiln_temp_k);
    write_frame_i32(vm, state, "live_anvil_x", snap.anvil_xz.0);
    write_frame_i32(vm, state, "live_anvil_z", snap.anvil_xz.1);
    write_frame_i32(vm, state, "live_anvil_top_y", snap.anvil_top_y);
    write_frame_i32(vm, state, "live_scroll_x", snap.scroll_xz.0);
    write_frame_i32(vm, state, "live_scroll_y", snap.scroll_y);
    write_frame_i32(vm, state, "live_scroll_z", snap.scroll_xz.1);
    write_frame_i32(vm, state, "live_scroll_open", if snap.scroll_open { 1 } else { 0 });
    write_frame_i32(vm, state, "live_weir_x", snap.weir_xz.0);
    write_frame_i32(vm, state, "live_weir_z", snap.weir_xz.1);
    write_frame_i32(vm, state, "live_weir_height", snap.weir_height);
    write_frame_i32(vm, state, "live_weir_water_rise", snap.weir_water_rise);
    write_frame_i32(vm, state, "live_felled_bits", snap.felled_bits);
    write_frame_i32(vm, state, "live_stump_x", snap.stump_xz.0);
    write_frame_i32(vm, state, "live_stump_z", snap.stump_xz.1);
}

fn build_mature_pt_state(worker: &mut OracleWorker) -> (Vec<u8>, WrelaInstance) {
    let path = root().join("cartridges/bench_v2/northlight_pt_slice.Wrela");
    let src = fs::read(&path).expect("read northlight_pt_slice.Wrela");
    let linked = worker.link_file(&path, &src).expect("link northlight_pt_slice");
    assert!(linked.accepted, "link failed: {}", linked.metadata);
    let wasm = worker
        .request(Operation::Inspect, &linked.artifact, "wasm")
        .expect("wasm compile");
    assert!(wasm.accepted, "wasm compile failed: {}", wasm.metadata);
    let initial = World::load_checked(worker, &linked.artifact).expect("load_checked");
    let bytes = initial.state().to_vec();
    let mut vm = WrelaHost::with_layout(initial.manifest.layout().into())
        .expect("host")
        .instantiate_cartridge(&wasm.artifact, &wasm.metadata, initial.manifest)
        .expect("instantiate");
    vm.state_mut().copy_from_slice(&bytes);
    for _ in 0..5140 {
        vm.step_v2(1_000_000_000).expect("step_v2");
    }
    (linked.artifact, vm)
}

#[test]
fn northlight_living_live_snapshot_1080p_zero_lsb_and_causal_controls() {
    let mut worker = spawn_worker();
    let ext_assets = load_ext_assets();
    assert!(ext_assets.is_some(), "expected northlight_v11 or northlight_v10 external assets");
    let (mode_tag, is_v11, bvh_bytes, tex_bytes) = ext_assets.unwrap();

    // 1. Run compiled NorthlightLiving.Wrela and extract real committed @snapshot!
    let live_snap = run_northlight_living_scenario(&mut worker, is_v11);

    // 2. Build mature NorthlightPtSlice Fold Valley state & attach external WBVH2+WPBR1 assets.
    let (linked, vm) = build_mature_pt_state(&mut worker);

    let mut state_live = vm.state().to_vec();
    write_frame_i32(&vm, &mut state_live, "use_ext_assets", 1);
    apply_live_snapshot(&vm, &mut state_live, &live_snap, true);
    let state_hash_before = fnv1a_64(&state_live);

    // 3. Render ALL THREE 1920x1080 0-LSB Apple M4 Metal == Wasmtime hero poses (`desk`, `terrace`, `waterline`)!
    let (w, h) = (1920usize, 1080usize);
    let init_pose = "\n449\n395\n1460\n115\n-80\n9\n1014";
    let wgsl_rep = request_multipass_linked(
        &mut worker,
        &linked,
        &state_live,
        "photoreal",
        w,
        h,
        "multipass-wgsl-view",
        init_pose,
    );
    let wgsl_src = std::str::from_utf8(&wgsl_rep.artifact).unwrap();
    validate_wgsl_zero_float(wgsl_src).expect("WGSL must contain zero floats");
    let wasm_rep = request_multipass_linked(
        &mut worker,
        &linked,
        &state_live,
        "photoreal",
        w,
        h,
        "multipass-wasm-view",
        init_pose,
    );

    let ctx = GpuContext::acquire().expect("acquire physical GPU");
    let adapter = ctx.info.name.clone();
    let mut mp = MultiPassScanout::new_with_ext(
        ctx.clone(),
        &wgsl_rep.artifact,
        &wgsl_rep.metadata,
        Some(bvh_bytes.as_slice()),
        Some(tex_bytes.as_slice()),
    )
    .expect("MultiPassScanout::new_with_ext 1080p");
    mp.set_snapshot(&state_live).expect("set_snapshot");

    let renders_dir = root().join(".wrela-renders");
    let extra_dir = std::env::var("WRELA_DUMP_LIVE_DIR").ok().map(PathBuf::from);

    let hero_poses: [(&str, [i32; 3], [i32; 4]); 3] = [
        ("desk", [0, 305, -140], [126, 0, 0, 1016]),
        ("terrace", [449, 395, 1460], [115, -80, 9, 1014]),
        ("waterline", [449, 145, 3109], [90, -60, 5, 1018]),
    ];
    for (name, eye, rotor) in hero_poses {
        mp.set_eye(eye, rotor).expect("set_eye");
        let t0 = Instant::now();
        mp.render(None).expect("render gpu");
        let rgb_gpu = mp.read_rgb().expect("read_rgb");
        let gpu_ms = t0.elapsed().as_secs_f64() * 1000.0;

        let t_w = Instant::now();
        let (rgb_wasm, _) = run_multipass_wasm_ext(
            &wasm_rep,
            &state_live,
            Some(bvh_bytes.as_slice()),
            Some(tex_bytes.as_slice()),
            Some((eye, rotor)),
        )
        .expect("render wasm 1080p");
        let wasm_s = t_w.elapsed().as_secs_f64();

        let max_lsb = rgb_gpu
            .iter()
            .zip(rgb_wasm.iter())
            .map(|(&a, &b)| a.abs_diff(b))
            .max()
            .unwrap_or(0);
        let magenta = rgb_gpu
            .chunks_exact(3)
            .filter(|p| p[0] > 230 && p[1] < 25 && p[2] > 230)
            .count();
        let hash = fnv1a_64(&rgb_gpu);
        println!(
            "[NorthlightLiving v11 {mode_tag} 1920x1080 {name}] adapter={adapter} \
             hash=0x{hash:016x} deltaLsb={max_lsb} magenta={magenta} gpu={gpu_ms:.2}ms wasm={wasm_s:.2}s"
        );
        assert_eq!(max_lsb, 0, "{name}: Metal GPU vs Wasmtime MUST be 0-LSB bit-exact");
        assert_eq!(magenta, 0, "{name}: zero magenta NaN/sentinel pixels");

        let out_main = renders_dir.join(format!("northlight_living_v11_{name}.png"));
        write_png_rgb(&out_main, w, h, &rgb_gpu);
        if let Some(ref d) = extra_dir {
            write_png_rgb(&d.join(format!("northlight_living_v11_{name}.png")), w, h, &rgb_gpu);
        }
    }
    assert_eq!(
        fnv1a_64(&state_live),
        state_hash_before,
        "Read-only observation MUST NOT perturb committed snapshot bytes"
    );

    // 4. Causal Intervention Suite (320x180 terrace pose, 0-LSB Metal == Wasmtime on EVERY intervention!)
    let (cw, ch) = (320usize, 180usize);
    let c_eye = [449, 395, 1460];
    let c_rot = [115, -80, 9, 1014];
    let wgsl_c = request_multipass_linked(
        &mut worker,
        &linked,
        &state_live,
        "photoreal",
        cw,
        ch,
        "multipass-wgsl-view",
        init_pose,
    );
    let mut mp_c = MultiPassScanout::new_with_ext(
        ctx,
        &wgsl_c.artifact,
        &wgsl_c.metadata,
        Some(bvh_bytes.as_slice()),
        Some(tex_bytes.as_slice()),
    )
    .expect("MultiPassScanout 320x180");
    mp_c.set_eye(c_eye, c_rot).expect("set_eye 320");

    let mut render_ctrl = |st: &[u8], label: &str| -> Vec<u8> {
        mp_c.set_snapshot(st).expect("set_snapshot ctrl");
        mp_c.render(None).expect("render ctrl");
        let g = mp_c.read_rgb().expect("read ctrl");
        let wasm_ctrl = request_multipass_linked(
            &mut worker,
            &linked,
            st,
            "photoreal",
            cw,
            ch,
            "multipass-wasm-view",
            init_pose,
        );
        let (w_rgb, _) = run_multipass_wasm_ext(
            &wasm_ctrl,
            st,
            Some(bvh_bytes.as_slice()),
            Some(tex_bytes.as_slice()),
            Some((c_eye, c_rot)),
        )
        .expect("wasm ctrl");
        assert_eq!(g, w_rgb, "{label}: Metal == Wasmtime MUST be 0-LSB bit-exact");
        g
    };

    let base_rgb = render_ctrl(&state_live, "live_baseline");

    // Control 1: Move all 3 8-shard NativeRig residents & change optical_zoom spacing -> must shift shards, shadows & reflections!
    let mut snap_moved = live_snap.clone();
    snap_moved.agent_xz[0].0 += 200;
    snap_moved.agent_xz[1].0 += 240;
    snap_moved.agent_pose[1] = 260 | (1 << 9) | (1 << 12); // shift optical_zoom!
    snap_moved.agent_xz[2].0 -= 180;
    let mut st_moved = state_live.clone();
    apply_live_snapshot(&vm, &mut st_moved, &snap_moved, true);
    let rgb_moved = render_ctrl(&st_moved, "ctrl_move_nativerig");
    let (c_res, s_res) = diff_rgb(&base_rgb, &rgb_moved);
    println!("[Causal Control 1: Move 3 8-shard NativeRig + optical_zoom] changed_px={c_res}/57600 sum_abs={s_res}");
    assert!(c_res > 400, "Moving 3 NativeRig residents must visibly shift pixels (got {c_res})");

    // Control 2: Extinguish kiln fire & cool forged iron bar (temp_k -> 290 K) -> removes 2200K embers, hot bar, firelight NEE & smoke!
    let mut snap_cold = live_snap.clone();
    snap_cold.kiln_temp_k = 290;
    let mut st_cold = state_live.clone();
    apply_live_snapshot(&vm, &mut st_cold, &snap_cold, true);
    let rgb_cold = render_ctrl(&st_cold, "ctrl_extinguish_kiln_anvil");
    let (c_kiln, s_kiln) = diff_rgb(&base_rgb, &rgb_cold);
    println!("[Causal Control 2: Extinguish 2200K kiln embers + forged iron bar] changed_px={c_kiln}/57600 sum_abs={s_kiln}");
    assert!(c_kiln > 400, "Extinguishing kiln & anvil fire must visibly change pixels (got {c_kiln})");

    // Control 3: Remove built river weir & upstream water rise -> removes weir & drops river depth!
    let mut snap_noweir = live_snap.clone();
    snap_noweir.weir_height = 0;
    snap_noweir.weir_water_rise = 0;
    let mut st_noweir = state_live.clone();
    apply_live_snapshot(&vm, &mut st_noweir, &snap_noweir, true);
    let rgb_noweir = render_ctrl(&st_noweir, "ctrl_remove_weir");
    let (c_weir, s_weir) = diff_rgb(&base_rgb, &rgb_noweir);
    println!("[Causal Control 3: Remove built weir & water rise] changed_px={c_weir}/57600 sum_abs={s_weir}");
    assert!(c_weir > 400, "Removing built weir must visibly change pixels (got {c_weir})");

    // Control 4: Close WaveScroll & remove felled stump+log -> confirms both render causally from committed state!
    let mut snap_no_scroll = live_snap.clone();
    snap_no_scroll.scroll_open = false;
    snap_no_scroll.felled_bits = 0;
    let mut st_ns = state_live.clone();
    apply_live_snapshot(&vm, &mut st_ns, &snap_no_scroll, true);
    let rgb_ns = render_ctrl(&st_ns, "ctrl_close_scroll_and_stump");
    let (c_ns, s_ns) = diff_rgb(&base_rgb, &rgb_ns);
    println!("[Causal Control 4: Close WaveScroll & remove felled stump+log] changed_px={c_ns}/57600 sum_abs={s_ns}");
    assert!(c_ns > 250, "Closing WaveScroll & removing stump must visibly change pixels (got {c_ns})");

    // Control 5: Live bridge vs static baseline (`live_mode == 0`)!
    let mut st_static = state_live.clone();
    apply_live_snapshot(&vm, &mut st_static, &live_snap, false);
    let rgb_static = render_ctrl(&st_static, "ctrl_static_baseline");
    let (c_stat, s_stat) = diff_rgb(&base_rgb, &rgb_static);
    println!("[Causal Control 5: Live NativeRig v11 bridge vs static baseline] changed_px={c_stat}/57600 sum_abs={s_stat}");
    assert!(c_stat > 2000, "Live NativeRig bridge must visibly populate Fold Valley (got {c_stat})");
}
