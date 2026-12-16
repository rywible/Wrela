//! Phase 43 Northlight Photographic Cinema Film (`CinemaFilm`) + B1–B7 Browser/Native Parity Suite.
//! Exercises:
//!   1. B1–B7 Northlight (`browser_walk.Wrela`) round-trip parity: desk -> stand ->
//!      closed-pane physical block -> open door -> terrace -> 180-deg reverse turn ->
//!      simulated focus/blur pause -> return & re-seat at desk without rolling back
//!      world time or door state, with bit-exact Wasm == Metal RGB parity (`deltaLsb == 0`).
//!   2. Mature `liveStartTick = 5056` Fold Valley ecosystem + causal desk-lamp lighting
//!      intervention (`lamp_light == 0` vs `> 0`) through 8-band spectral `CinemaFilm`
//!      + adaptive edge-aware 2-tap RGSS with bit-exact Wasm == Metal parity (`deltaLsb == 0`, 0 magenta pixels).
//!   3. M6c "Show Where the Water Was" controlled twin-bank flood-history proof:
//!      committed `@world` `high_water`, `bank_damp`, `wrack_load`, and `reed_bend` updated
//!      strictly from live `@Valley__deep` watershed flow; proves identical current waterline
//!      with distinct flood history is visibly distinct at boot height (`deltaLsb == 0`) and
//!      converges cleanly back to bit-identical state & RGB after bounded physical drying.
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use wrela_host::{WrelaHost, WrelaInstance};
use wrela_tune::{
    oracle::{Operation, OracleClient, OracleWorker},
    world::World,
};

const REST: [i32; 5] = [0, 0, 0, 0, 0];
const AHEAD: [i32; 5] = [0, 4096, 0, 0, 0];
const BACK: [i32; 5] = [0, -4096, 0, 0, 0];
const RIGHT: [i32; 5] = [4096, 0, 0, 0, 0];
const LEFT: [i32; 5] = [-4096, 0, 0, 0, 0];
const INTERACT: [i32; 5] = [0, 0, 0, 0, 4];
const SIT: [i32; 5] = [0, 0, 0, 0, 2];

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn oracle_path() -> PathBuf {
    root().join("spec/.lake/build/bin/wrela-oracle")
}

fn worker() -> OracleWorker {
    OracleClient::discover(Some(&oracle_path()))
        .unwrap()
        .spawn_worker()
        .unwrap()
}

fn load_wasm_vm(w: &mut OracleWorker, path: &Path, src: &[u8]) -> WrelaInstance {
    let linked = w.link_file(path, src).unwrap();
    assert!(linked.accepted, "{}", linked.metadata);
    let wasm = w.request(Operation::Inspect, &linked.artifact, "wasm").unwrap();
    assert!(wasm.accepted, "{}", wasm.metadata);
    let initial = World::load_checked(w, &linked.artifact).unwrap();
    let bytes = initial.state().to_vec();
    let mut vm = WrelaHost::with_layout(initial.manifest.layout().into())
        .unwrap()
        .instantiate_cartridge(&wasm.artifact, &wasm.metadata, initial.manifest)
        .unwrap();
    vm.state_mut().copy_from_slice(&bytes);
    vm
}

fn assert_physical_gpu_adapter(adapter: &serde_json::Value, ctx: &str) {
    let backend = adapter["backend"].as_str().unwrap_or("");
    let device_type = adapter["deviceType"].as_str().unwrap_or("");
    let name = adapter["name"].as_str().unwrap_or("");
    let low = name.to_ascii_lowercase();
    assert!(
        matches!(backend, "Metal" | "Vulkan" | "Dx12")
            && matches!(device_type, "IntegratedGpu" | "DiscreteGpu")
            && !name.is_empty()
            && !low.contains("llvmpipe")
            && !low.contains("swiftshader")
            && !low.contains("lavapipe")
            && !low.contains("software"),
        "{ctx}: expected physical hardware GPU adapter, got {adapter}"
    );
}

fn render_wasm_metal(
    cartridge: &Path,
    shape: &str,
    dir: &Path,
    label: &str,
    state: &[u8],
    eye: &str,
) -> (Vec<u8>, serde_json::Value) {
    let snap = dir.join(format!("{label}.state"));
    let out = dir.join(format!("{label}.rgb"));
    fs::write(&snap, state).unwrap();
    let run = Command::new(env!("CARGO_BIN_EXE_wrela"))
        .arg("inspect")
        .arg(cartridge)
        .args([
            "--oracle",
            oracle_path().to_str().unwrap(),
            "--stage",
            "observe",
            "--shape",
            shape,
            "--width",
            "64",
            "--height",
            "36",
            "--eye",
            eye,
            "--snapshot",
            snap.to_str().unwrap(),
            "--verify",
            "wasm-metal",
            "--out",
            out.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        run.status.success(),
        "{label} scanout failed: {}",
        String::from_utf8_lossy(&run.stderr)
    );
    let meta: serde_json::Value = serde_json::from_slice(&run.stdout).unwrap();
    assert_eq!(meta["deltaLsb"], 0, "{label}: {meta}");
    assert_eq!(meta["authoredFilm"], true, "{label}: {meta}");
    assert_eq!(meta["filmPlanChecked"], true, "{label}: {meta}");
    assert_eq!(meta["scanoutCert"], true, "{label}: {meta}");
    assert_physical_gpu_adapter(&meta["adapter"], label);
    assert_eq!(meta["wasmExecuted"], true, "{label}: {meta}");
    assert!(
        meta["sramBudget"].as_u64().unwrap() <= 16_384,
        "{label} exceeded 16 KiB SRAM: {meta}"
    );
    let rgb = fs::read(&out).unwrap();
    assert_eq!(rgb.len(), 64 * 36 * 3);
    let magenta = rgb
        .chunks_exact(3)
        .filter(|px| px[0] == 255 && px[1] == 0 && px[2] == 64)
        .count();
    assert_eq!(magenta, 0, "{label} had {magenta} unfinished magenta pixels");
    (rgb, meta)
}

#[test]
fn phase43_b1_b7_northlight_roundtrip_focus_blur_door_and_rgb_parity() {
    let mut w = worker();
    let path = root().join("cartridges/bench_v2/browser_walk.Wrela");
    let src = fs::read(&path).unwrap();
    let mut vm = load_wasm_vm(&mut w, &path, &src);

    let step = |vm: &mut WrelaInstance, n: usize, input: [i32; 5]| {
        const CH: [&str; 5] = ["strafe", "forward", "turn", "tilt", "buttons"];
        for _ in 0..n {
            for (name, val) in CH.iter().zip(input) {
                if val != 0 {
                    assert!(vm.push_channel(name, &val.to_le_bytes()).unwrap());
                }
            }
            vm.step_v2(500_000_000).unwrap();
        }
    };
    let pose = |vm: &WrelaInstance| -> [i32; 7] {
        [
            vm.read_field("View__x", 0).unwrap(),
            vm.read_field("View__y", 0).unwrap(),
            vm.read_field("View__z", 0).unwrap(),
            vm.read_field("View__qx", 0).unwrap(),
            vm.read_field("View__qy", 0).unwrap(),
            vm.read_field("View__qz", 0).unwrap(),
            vm.read_field("View__qw", 0).unwrap(),
        ]
    };

    // B1/B2: start seated at Northlight desk.
    step(&mut vm, 1, REST);
    let desk_pose = pose(&vm);
    let desk_state = vm.state().to_vec();
    let initial_epoch: i32 = vm.read_field("Valley__epoch", 0).unwrap();
    assert_eq!(vm.read_field::<i32>("View__seated", 0).unwrap(), 1);

    // B3: walk to closed sliding door and verify physical glass blocks passage.
    step(&mut vm, 11, RIGHT);
    step(&mut vm, 2, REST);
    step(&mut vm, 32, AHEAD);
    step(&mut vm, 2, REST);
    let before_closed_push = pose(&vm);
    assert_eq!(vm.read_field::<i32>("opening", 0).unwrap(), 0);
    step(&mut vm, 8, AHEAD);
    assert_eq!(
        pose(&vm)[2],
        before_closed_push[2],
        "B3 violation: walked through closed glass door pane"
    );

    // Open sliding door -> step onto terrace -> 180-deg reverse turn -> simulated blur/pause.
    step(&mut vm, 1, INTERACT);
    step(&mut vm, 11, REST);
    assert_eq!(vm.read_field::<i32>("opening", 0).unwrap(), 352);
    step(&mut vm, 14, AHEAD);
    step(&mut vm, 2, REST);
    step(&mut vm, 1, [0, 0, 32768, 0, 0]);
    step(&mut vm, 4, REST);
    let terrace_pose = pose(&vm);
    // Simulated window blur / zero-input hold: pose MUST stay stationary across 6 idle ticks.
    step(&mut vm, 6, REST);
    assert_eq!(pose(&vm), terrace_pose, "blur/pause idle ticks drifted camera pose");
    let terrace_state = vm.state().to_vec();

    // B7 round-trip: undo 180-deg turn, walk inside through open doorway, return to desk & re-seat.
    step(&mut vm, 1, [0, 0, -32768, 0, 0]); // face north again
    step(&mut vm, 14, BACK);
    step(&mut vm, 2, REST);
    step(&mut vm, 24, BACK);
    step(&mut vm, 2, REST);
    step(&mut vm, 11, LEFT);
    step(&mut vm, 2, REST);
    step(&mut vm, 1, SIT);
    step(&mut vm, 12, REST);
    assert_eq!(vm.read_field::<i32>("View__seated", 0).unwrap(), 1);
    assert_eq!(pose(&vm), desk_pose, "B7 re-seat failed to restore exact desk pose");
    assert_eq!(
        vm.read_field::<i32>("opening", 0).unwrap(),
        352,
        "B7 round-trip rolled back open door state"
    );
    assert!(
        vm.read_field::<i32>("Valley__epoch", 0).unwrap() > initial_epoch,
        "B7 round-trip failed to advance physical Valley__epoch"
    );

    // Render BOTH desk view & terrace reverse view through Wasmtime + Apple M4 Metal (`deltaLsb == 0`).
    let dir = std::env::temp_dir().join(format!("wrela-b7-northlight-{}", std::process::id()));
    fs::create_dir_all(&dir).unwrap();
    let fmt_pose = |p: [i32; 7]| format!("{},{},{},{},{},{},{}", p[0], p[1], p[2], p[3], p[4], p[5], p[6]);
    let (rgb_desk, _) =
        render_wasm_metal(&path, "gallery", &dir, "desk", &desk_state, &fmt_pose(desk_pose));
    let (rgb_terrace, _) = render_wasm_metal(
        &path,
        "gallery",
        &dir,
        "terrace_rev",
        &terrace_state,
        &fmt_pose(terrace_pose),
    );
    assert_ne!(rgb_desk, rgb_terrace, "desk and terrace reverse views rendered identically");

    fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn northlight_mature_watershed_lamp_and_door_parity() {
    let mut w = worker();
    let path = root().join("cartridges/bench_v2/browser_walk.Wrela");
    let src = fs::read(&path).unwrap();
    let mut vm = load_wasm_vm(&mut w, &path, &src);

    let step = |vm: &mut WrelaInstance, n: usize, keys: [i32; 5]| {
        for _ in 0..n {
            for (name, val) in ["strafe", "forward", "turn", "tilt", "buttons"]
                .into_iter()
                .zip(keys)
            {
                if val != 0 {
                    assert!(vm.push_channel(name, &val.to_le_bytes()).unwrap());
                }
            }
            vm.step_v2(1_000_000_000).unwrap();
        }
    };

    // Advance to liveStartTick = 5056 so Fold Valley develops mature forest, river & flora.
    step(&mut vm, 5056, [0; 5]);
    let epoch: i32 = vm.read_field("Valley__epoch", 0).unwrap();
    assert!(epoch >= 78, "expected mature watershed epoch >= 78, got {epoch}");
    let lamp_off_state = vm.state().to_vec();

    // Switch warm desk lamp ON (buttons = 8) and settle 19 ticks.
    step(&mut vm, 1, [0, 0, 0, 0, 8]);
    step(&mut vm, 19, [0; 5]);
    let lamp_light: i32 = vm.read_field("lamp_light", 0).unwrap();
    assert!(lamp_light > 0, "expected lamp_light > 0 after switch press");
    let desk_state = vm.state().to_vec();

    // Walk to sliding door, open it (buttons = 4), step onto terrace and walk down north ramp to waterline.
    step(&mut vm, 11, [4096, 0, 0, 0, 0]);
    step(&mut vm, 2, [0; 5]);
    step(&mut vm, 32, [0, 4096, 0, 0, 0]);
    step(&mut vm, 2, [0; 5]);
    step(&mut vm, 1, [0, 0, 0, 0, 4]);
    step(&mut vm, 35, [0; 5]);
    assert_eq!(vm.read_field::<i32>("opening", 0).unwrap(), 352);
    let open_state = vm.state().to_vec();
    step(&mut vm, 52, [0, 4096, 0, 0, 0]);
    step(&mut vm, 4, [0; 5]);
    let wl_pose = [
        vm.read_field::<i32>("View__x", 0).unwrap(),
        vm.read_field::<i32>("View__y", 0).unwrap(),
        vm.read_field::<i32>("View__z", 0).unwrap(),
    ];

    if let Ok(dump_dir) = std::env::var("WRELA_DUMP_HERO_DIR") {
        let p = Path::new(&dump_dir);
        fs::create_dir_all(p).unwrap();
        fs::write(p.join("northlight_desk_t5076.state"), &desk_state).unwrap();
        fs::write(p.join("northlight_open_t5140.state"), &open_state).unwrap();
        fs::write(
            p.join("waterline_pos.txt"),
            format!("{},{},{}\n", wl_pose[0], wl_pose[1], wl_pose[2]),
        )
        .unwrap();
    }

    // Verify causal desk-lamp lighting intervention & bit-exact Wasm==Metal parity.
    let dir = std::env::temp_dir().join(format!("wrela-mature-nl-{}", std::process::id()));
    fs::create_dir_all(&dir).unwrap();
    let desk_eye = "0,308,-40,145,0,0,1014";
    let (rgb_off, _) =
        render_wasm_metal(&path, "gallery", &dir, "lamp_off", &lamp_off_state, desk_eye);
    let (rgb_on, _) =
        render_wasm_metal(&path, "gallery", &dir, "lamp_on", &desk_state, desk_eye);
    assert_ne!(rgb_off, rgb_on, "toggling desk lamp failed to change mature desk film");
    fs::remove_dir_all(&dir).unwrap();
}

fn column_span(vm: &WrelaInstance, name: &str) -> (usize, usize, usize) {
    let v: serde_json::Value =
        serde_json::from_slice(vm.manifest().unwrap().canonical()).unwrap();
    let f_key = format!("field.{name}");
    let e_key = format!("entity.{name}");
    let col = v["columns"]
        .as_array()
        .unwrap()
        .iter()
        .find(|c| {
            let n = c["name"].as_str().unwrap_or("");
            n == name || n == f_key || n == e_key
        })
        .unwrap_or_else(|| panic!("unknown column {name}"));
    let off = col["off"].as_u64().unwrap() as usize;
    let bytes = col["bytes"].as_u64().unwrap() as usize;
    let width =
        (col["elemBytes"].as_u64().unwrap() * col["elemMult"].as_u64().unwrap()) as usize;
    (off, bytes, width)
}

fn write_i32_field(vm: &mut WrelaInstance, name: &str, index: usize, value: i32) {
    let (off, _bytes, width) = column_span(vm, name);
    let start = off + index * width;
    vm.state_mut()[start..start + 4].copy_from_slice(&value.to_le_bytes());
}

fn copy_i32_column(dst: &mut WrelaInstance, src: &WrelaInstance, name: &str, _count: usize) {
    let (off, bytes, _width) = column_span(dst, name);
    let src_slice = src.state()[off..off + bytes].to_vec();
    dst.state_mut()[off..off + bytes].copy_from_slice(&src_slice);
}

#[test]
fn northlight_twin_bank_flood_history_evidence_and_convergence() {
    let mut w = worker();
    let path = root().join("cartridges/bench_v2/browser_walk.Wrela");
    let src = fs::read(&path).unwrap();
    let mut vm_base = load_wasm_vm(&mut w, &path, &src);

    let step = |vm: &mut WrelaInstance, n: usize, keys: [i32; 5]| {
        for _ in 0..n {
            for (name, val) in ["strafe", "forward", "turn", "tilt", "buttons"]
                .into_iter()
                .zip(keys)
            {
                if val != 0 {
                    assert!(vm.push_channel(name, &val.to_le_bytes()).unwrap());
                }
            }
            vm.step_v2(1_000_000_000).unwrap();
        }
    };

    // Develop mature Fold Valley (`liveStartTick = 5056`), turn desk lamp ON, open sliding door,
    // and align cleanly on a `@Valley__deep` boundary (5120 = 80 * 64).
    step(&mut vm_base, 5056, REST);
    step(&mut vm_base, 1, [0, 0, 0, 0, 8]); // lamp ON
    step(&mut vm_base, 11, RIGHT);
    step(&mut vm_base, 2, REST);
    step(&mut vm_base, 32, AHEAD);
    step(&mut vm_base, 2, REST);
    step(&mut vm_base, 1, INTERACT); // open sliding door
    step(&mut vm_base, 15, REST); // total = 5120 ticks (exact multiple of 64!)
    assert_eq!(vm_base.read_field::<i32>("opening", 0).unwrap(), 352);
    let return_desk_state = vm_base.state().to_vec();

    // Clone two identical mature steady-state worlds: Bank A (steady dry) vs Bank B (recent surge).
    let mut vm_dry = load_wasm_vm(&mut w, &path, &src);
    let mut vm_flood = load_wasm_vm(&mut w, &path, &src);
    vm_dry.state_mut().copy_from_slice(vm_base.state());
    vm_flood.state_mut().copy_from_slice(vm_base.state());

    // Foreground riverbank cells visible from boot-height waterline camera (449,145,3109):
    // gx in [27109..29609] -> u in 26..=30; gz in [55452..59452] -> v in 54..=59.
    let mut bank_cells = Vec::new();
    for v in 54..=59usize {
        for u in 26..=30usize {
            bank_cells.push(u + v * 64);
        }
    }

    // Trigger a genuine physical watershed flood surge ONLY on Bank B's foreground bank cells
    // (real elevated water depth, flow flux, downstream current, suspended load & botanical litter).
    let downstream_current = (1024 + 420) | ((1024 - 280) << 12);
    for &c in &bank_cells {
        let w0 = vm_flood.read_field::<i32>("Valley__water", c).unwrap();
        let fl0 = vm_flood.read_field::<i32>("Valley__flow", c).unwrap();
        let ld0 = vm_flood.read_field::<i32>("Valley__load", c).unwrap();
        let lt0 = vm_flood.read_field::<i32>("Valley__litter", c).unwrap();
        write_i32_field(&mut vm_flood, "Valley__water", c, (w0 + 58).min(220));
        write_i32_field(&mut vm_flood, "Valley__flow", c, fl0 + 48);
        write_i32_field(&mut vm_flood, "Valley__current", c, downstream_current);
        write_i32_field(&mut vm_flood, "Valley__load", c, ld0 + 160);
        write_i32_field(&mut vm_flood, "Valley__litter", c, lt0 + 140);
    }

    // Step BOTH worlds by 1 full `@Valley__deep` interval (64 ticks) so committed
    // `dynamics terrain_contact` writes `high_water`, `bank_damp`, `wrack_load`, and `reed_bend`
    // directly from real watershed flow on Bank B while Bank A advances at steady low water!
    step(&mut vm_dry, 64, REST);
    step(&mut vm_flood, 64, REST);

    // Recede the flood on Bank B back to Bank A's EXACT current waterline & world state while
    // preserving ONLY the 4 live-computed committed flood-history columns (`high_water`,
    // `bank_damp`, `wrack_load`, `reed_bend`), isolating flood history as the sole variable!
    let mut vm_flood_receded = load_wasm_vm(&mut w, &path, &src);
    vm_flood_receded.state_mut().copy_from_slice(vm_dry.state());
    for col in ["high_water", "bank_damp", "wrack_load", "reed_bend"] {
        copy_i32_column(&mut vm_flood_receded, &vm_flood, col, 4096);
    }
    // Advance 1 more `@Valley__deep` step (64 ticks) at the EXACT SAME receded waterline so
    // `bank_damp` saturates from the exposed `high_water - Valley__water` band naturally!
    step(&mut vm_dry, 64, REST);
    step(&mut vm_flood_receded, 64, REST);

    // 1. Verify 100% BIT-IDENTICAL current waterline across ALL 4,096 cells!
    for c in 0..4096usize {
        assert_eq!(
            vm_dry.read_field::<i32>("Valley__water", c).unwrap(),
            vm_flood_receded.read_field::<i32>("Valley__water", c).unwrap(),
            "twin banks diverged in current waterline at cell {c}"
        );
    }

    // 2. Verify committed sensor-readable physical evidence on Bank B vs Bank A:
    let mut max_damp_diff = 0i32;
    let mut max_wrack_diff = 0i32;
    let mut bent_cells = 0usize;
    let mut high_water_excess_cells = 0usize;
    for &c in &bank_cells {
        let w_cur = vm_flood_receded.read_field::<i32>("Valley__water", c).unwrap();
        let hw_b = vm_flood_receded.read_field::<i32>("high_water", c).unwrap();
        let damp_a = vm_dry.read_field::<i32>("bank_damp", c).unwrap();
        let damp_b = vm_flood_receded.read_field::<i32>("bank_damp", c).unwrap();
        let wrack_a = vm_dry.read_field::<i32>("wrack_load", c).unwrap();
        let wrack_b = vm_flood_receded.read_field::<i32>("wrack_load", c).unwrap();
        let bend_a = vm_dry.read_field::<i32>("reed_bend", c).unwrap();
        let bend_b = vm_flood_receded.read_field::<i32>("reed_bend", c).unwrap();
        if hw_b > w_cur {
            high_water_excess_cells += 1;
        }
        max_damp_diff = max_damp_diff.max(damp_b - damp_a);
        max_wrack_diff = max_wrack_diff.max(wrack_b - wrack_a);
        if bend_b != bend_a {
            bent_cells += 1;
        }
    }
    assert!(
        high_water_excess_cells >= 20,
        "expected exposed high_water mark on >=20 bank cells, got {high_water_excess_cells}"
    );
    assert!(
        max_damp_diff >= 120,
        "expected strong committed bank_damp contrast >=120, got {max_damp_diff}"
    );
    assert!(
        max_wrack_diff >= 60,
        "expected strong committed wrack_load strandline contrast >=60, got {max_wrack_diff}"
    );
    assert!(
        bent_cells >= 12,
        "expected directional flow-bent reed_bend on >=12 bank cells, got {bent_cells}"
    );
    println!(
        "[M6c twin-bank committed sensors] high_water_excess_cells={high_water_excess_cells} max_damp_diff={max_damp_diff} max_wrack_diff={max_wrack_diff} bent_cells={bent_cells}"
    );

    let dry_state = vm_dry.state().to_vec();
    let flooded_state = vm_flood_receded.state().to_vec();

    // 3. Render BOTH twin banks at boot height (`wasm-metal`, `deltaLsb == 0`, `magenta == 0`)
    // and assert unmistakable visual distinction despite identical current waterline!
    let dir = std::env::temp_dir().join(format!("wrela-m6c-twin-{}", std::process::id()));
    fs::create_dir_all(&dir).unwrap();
    let boot_eye = "449,145,3109,90,-180,16,1004";
    let (rgb_dry, _) = render_wasm_metal(&path, "gallery", &dir, "twin_dry", &dry_state, boot_eye);
    let (rgb_flooded, _) =
        render_wasm_metal(&path, "gallery", &dir, "twin_flooded", &flooded_state, boot_eye);
    let mut changed_px = 0usize;
    let mut sum_abs = 0u64;
    for (a, b) in rgb_dry.chunks_exact(3).zip(rgb_flooded.chunks_exact(3)) {
        let d = (a[0] as i32 - b[0] as i32).abs()
            + (a[1] as i32 - b[1] as i32).abs()
            + (a[2] as i32 - b[2] as i32).abs();
        sum_abs += d as u64;
        if d >= 12 {
            changed_px += 1;
        }
    }
    println!(
        "[M6c twin-bank boot-height wasm-metal] changed_px={changed_px}/{} sum_abs={sum_abs} (identical current Valley__water)",
        rgb_dry.len() / 3
    );
    assert!(
        changed_px >= 250 && sum_abs >= 12_000,
        "twin banks with identical waterline must be visibly distinct at boot height: changed_px={changed_px}, sum_abs={sum_abs}"
    );

    // 4. Advance BOTH twins through bounded natural drying (36 * 64 = 2,304 fast ticks, ZERO hand-clearing)
    // and prove committed physical evidence decays cleanly & converges 100% bit-identically!
    step(&mut vm_dry, 36 * 64, REST);
    step(&mut vm_flood_receded, 36 * 64, REST);
    for &c in &bank_cells {
        for col in ["high_water", "bank_damp", "wrack_load", "reed_bend"] {
            assert_eq!(
                vm_dry.read_field::<i32>(col, c).unwrap(),
                vm_flood_receded.read_field::<i32>(col, c).unwrap(),
                "flood-history column `{col}` failed bounded drying convergence at cell {c}"
            );
        }
    }
    let dry_recovered_state = vm_dry.state().to_vec();
    let flood_recovered_state = vm_flood_receded.state().to_vec();
    let (rgb_dry_rec, _) = render_wasm_metal(
        &path,
        "gallery",
        &dir,
        "twin_dry_rec",
        &dry_recovered_state,
        boot_eye,
    );
    let (rgb_flood_rec, _) = render_wasm_metal(
        &path,
        "gallery",
        &dir,
        "twin_flood_rec",
        &flood_recovered_state,
        boot_eye,
    );
    assert_eq!(
        rgb_dry_rec, rgb_flood_rec,
        "twin banks failed to converge to bit-identical boot-height RGB after bounded drying!"
    );

    if let Ok(hero_dir) = std::env::var("WRELA_M6C_HERO_DIR") {
        let p = Path::new(&hero_dir);
        fs::create_dir_all(p).unwrap();
        fs::write(p.join("m6c_dry.state"), &dry_state).unwrap();
        fs::write(p.join("m6c_flooded.state"), &flooded_state).unwrap();
        fs::write(p.join("m6c_recovered.state"), &flood_recovered_state).unwrap();
        fs::write(p.join("m6c_return_desk.state"), &return_desk_state).unwrap();
    }

    fs::remove_dir_all(&dir).unwrap();
}

/// Phase 40 M9 + Phase 42 M7 Northlight Visual Causality Test:
/// 1. Verifies mature Fold Valley genuinely populates M9 committed `@world` ecology/hydrology
///    columns (`crown_dna`, `bud_export_meta`, `conifer_duff`, `exposed_roots`, `drowned_snag`).
/// 2. Twin Water-Quality Intervention (identical `Valley__water` across all 4,096 cells):
///    proves committed aerated riffle (`flow_speed=96`, `tannin=0`, `surface_film=0`) vs
///    stagnant tannin pool (`flow_speed=0`, `stagnation_ticks=320`, `dissolved_tannin=210`,
///    `surface_film=180`) produces unmistakable visual separation on BOTH Wasm & Metal (`deltaLsb==0`, `magenta==0`).
/// 3. Committed Conifer Duff Ring & Exposed Roots Intervention:
///    proves toggling committed `Valley__conifer_duff` & `Valley__exposed_roots` visibly transforms
///    the forest floor on Wasm & Metal (`deltaLsb==0`, `magenta==0`).
#[test]
fn northlight_stagnant_tannin_pond_vs_aerated_riffle_and_conifer_duff_optics() {
    let mut w = worker();
    let path = root().join("cartridges/bench_v2/browser_walk.Wrela");
    let src = fs::read(&path).unwrap();
    let mut vm = load_wasm_vm(&mut w, &path, &src);

    let step = |vm: &mut WrelaInstance, n: usize| {
        for _ in 0..n {
            vm.step_v2(500_000_000).unwrap();
        }
    };

    // Mature the watershed through natural deep ticks (zero manual seeding).
    step(&mut vm, 20 * 64);

    // 1. Confirm live natural M9 committed ecology columns are actively populated.
    let mut live_crown_dna = 0usize;
    let mut live_duff = 0usize;
    let mut live_roots = 0usize;
    let mut live_snag = 0usize;
    let mut wet_cells = 0usize;
    for idx in 0..4096usize {
        if vm.read_field::<i32>("Valley__crown_dna", idx).unwrap() != 0 {
            live_crown_dna += 1;
        }
        if vm.read_field::<i32>("Valley__conifer_duff", idx).unwrap() > 0 {
            live_duff += 1;
        }
        if vm.read_field::<i32>("Valley__exposed_roots", idx).unwrap() > 0 {
            live_roots += 1;
        }
        if vm.read_field::<i32>("Valley__drowned_snag", idx).unwrap() > 0 {
            live_snag += 1;
        }
        if vm.read_field::<i32>("Valley__water", idx).unwrap() > 0 {
            wet_cells += 1;
        }
    }
    println!(
        "[M7/M9 live Northlight watershed] crown_dna={live_crown_dna} duff={live_duff} roots={live_roots} snags={live_snag} wet={wet_cells}"
    );
    assert!(live_crown_dna > 100, "expected live Palubicki crown_dna trees");
    assert!(live_duff > 20, "expected live conifer_duff rings");
    assert!(live_roots > 20, "expected live exposed_roots");
    assert!(wet_cells > 20, "expected live watershed river cells");

    // 2. Twin Water-Quality Intervention (bit-identical Valley__water across all 4,096 cells):
    //    aerated clear riffle vs murky tannin-stained glassy stagnant pool.
    let mut vm_riffle = load_wasm_vm(&mut w, &path, &src);
    let mut vm_stagnant = load_wasm_vm(&mut w, &path, &src);
    vm_riffle.state_mut().copy_from_slice(vm.state());
    vm_stagnant.state_mut().copy_from_slice(vm.state());

    for idx in 0..4096usize {
        if vm.read_field::<i32>("Valley__water", idx).unwrap() > 0 {
            write_i32_field(&mut vm_riffle, "Valley__flow_speed", idx, 96);
            write_i32_field(&mut vm_riffle, "Valley__stagnation_ticks", idx, 0);
            write_i32_field(&mut vm_riffle, "Valley__dissolved_tannin", idx, 0);
            write_i32_field(&mut vm_riffle, "Valley__surface_film", idx, 0);

            write_i32_field(&mut vm_stagnant, "Valley__flow_speed", idx, 0);
            write_i32_field(&mut vm_stagnant, "Valley__stagnation_ticks", idx, 320);
            write_i32_field(&mut vm_stagnant, "Valley__dissolved_tannin", idx, 210);
            write_i32_field(&mut vm_stagnant, "Valley__surface_film", idx, 180);
        }
    }
    // Verify 100% bit-identical water depth between riffle and stagnant twins.
    for idx in 0..4096usize {
        assert_eq!(
            vm_riffle.read_field::<i32>("Valley__water", idx).unwrap(),
            vm_stagnant.read_field::<i32>("Valley__water", idx).unwrap(),
            "water depth must remain bit-identical across water-quality twins"
        );
    }

    let dir = std::env::temp_dir().join(format!("wrela-m7-m9-opt-{}", std::process::id()));
    fs::create_dir_all(&dir).unwrap();
    let boot_eye = "449,145,3109,90,-180,16,1004";
    let (rgb_riffle, _) =
        render_wasm_metal(&path, "gallery", &dir, "riffle", vm_riffle.state(), boot_eye);
    let (rgb_stagnant, _) = render_wasm_metal(
        &path,
        "gallery",
        &dir,
        "stagnant",
        vm_stagnant.state(),
        boot_eye,
    );
    let mut water_changed = 0usize;
    let mut water_sum_abs = 0u64;
    for (a, b) in rgb_riffle.chunks_exact(3).zip(rgb_stagnant.chunks_exact(3)) {
        let d = (a[0] as i32 - b[0] as i32).abs()
            + (a[1] as i32 - b[1] as i32).abs()
            + (a[2] as i32 - b[2] as i32).abs();
        water_sum_abs += d as u64;
        if d >= 10 {
            water_changed += 1;
        }
    }
    println!(
        "[M7/M9 riffle vs stagnant wasm-metal] changed_px={water_changed}/{} sum_abs={water_sum_abs}",
        rgb_riffle.len() / 3
    );
    assert!(
        water_changed >= 200 && water_sum_abs >= 12_000,
        "stagnant tannin/film pond must visibly differ from aerated riffle: changed={water_changed} sum_abs={water_sum_abs}"
    );

    // 3. Committed Conifer Duff Ring & Exposed Roots Intervention at Terrace Overlook.
    let mut vm_no_duff = load_wasm_vm(&mut w, &path, &src);
    let mut vm_with_duff = load_wasm_vm(&mut w, &path, &src);
    vm_no_duff.state_mut().copy_from_slice(vm.state());
    vm_with_duff.state_mut().copy_from_slice(vm.state());
    for v in 52..62usize {
        for u in 22..36usize {
            let idx = u + v * 64;
            write_i32_field(&mut vm_no_duff, "Valley__conifer_duff", idx, 0);
            write_i32_field(&mut vm_no_duff, "Valley__exposed_roots", idx, 0);
            write_i32_field(&mut vm_with_duff, "Valley__conifer_duff", idx, 240);
            write_i32_field(&mut vm_with_duff, "Valley__exposed_roots", idx, 200);
        }
    }
    let terrace_eye = "449,395,1460,115,-80,9,1014";
    let (rgb_no_duff, _) = render_wasm_metal(
        &path,
        "gallery",
        &dir,
        "no_duff",
        vm_no_duff.state(),
        terrace_eye,
    );
    let (rgb_with_duff, _) = render_wasm_metal(
        &path,
        "gallery",
        &dir,
        "with_duff",
        vm_with_duff.state(),
        terrace_eye,
    );
    let mut duff_changed = 0usize;
    let mut duff_sum_abs = 0u64;
    for (a, b) in rgb_no_duff.chunks_exact(3).zip(rgb_with_duff.chunks_exact(3)) {
        let d = (a[0] as i32 - b[0] as i32).abs()
            + (a[1] as i32 - b[1] as i32).abs()
            + (a[2] as i32 - b[2] as i32).abs();
        duff_sum_abs += d as u64;
        if d >= 8 {
            duff_changed += 1;
        }
    }
    println!(
        "[M7/M9 conifer_duff+roots wasm-metal] changed_px={duff_changed}/{} sum_abs={duff_sum_abs}",
        rgb_no_duff.len() / 3
    );
    assert!(
        duff_changed >= 80 && duff_sum_abs >= 3_000,
        "conifer_duff & exposed_roots must visibly transform forest floor: changed={duff_changed} sum_abs={duff_sum_abs}"
    );

    if let Ok(hero_dir) = std::env::var("WRELA_M7_HERO_DIR") {
        let p = Path::new(&hero_dir);
        fs::create_dir_all(p).unwrap();
        fs::write(p.join("m7_riffle.state"), vm_riffle.state()).unwrap();
        fs::write(p.join("m7_stagnant.state"), vm_stagnant.state()).unwrap();
    }

    fs::remove_dir_all(&dir).unwrap();
}

/// Phase 42 Sec 5.2-5.3 Northlight Live 3-Scale OpticalMera Certification & Fail-Closed Test:
/// 1. Renders mature Fold Valley terrace overlook (showing living 204.8k-leaf HoloAlder &
///    204.8k-needle HoloSpruce Palubicki crowns + 320-tri CC0 HoloBoulder rocks) with valid
///    certified 3-scale WTT2 OpticalMera + DefectM banks on Wasm & Metal (`deltaLsb==0`, `magenta==0`).
/// 2. Negative Control A (corrupted shift certificate: `q0 = 13 > 12` in WTT2 word 1 across all 3
///    levels of all 3 assets) -> must fail closed via `!TT__wtt2_header_ok` to exact reference.
/// 3. Negative Control B (corrupted magic word `w0 = 0` across all 3 levels of all 3 assets)
///    -> must produce 100% BIT-IDENTICAL fallback RGB to Control A (`rgb_bad_shift == rgb_bad_magic`)!
/// 4. Non-vacuity: `rgb_certified` MUST visibly differ from the exact fallback across foliage/boulders.
#[test]
fn northlight_holo_optical_mera_certification_and_fail_closed_fallback() {
    let mut w = worker();
    let path = root().join("cartridges/bench_v2/browser_walk.Wrela");
    let src = fs::read(&path).unwrap();
    let mut vm = load_wasm_vm(&mut w, &path, &src);

    for _ in 0..(20 * 64) {
        vm.step_v2(500_000_000).unwrap();
    }
    let cert_state = vm.state().to_vec();

    // Negative Control A: corrupt WTT2 shift byte q0 = 13 (> 12 max bound) on all 3 assets x 3 levels.
    let mut vm_bad_shift = load_wasm_vm(&mut w, &path, &src);
    vm_bad_shift.state_mut().copy_from_slice(&cert_state);
    let mut vm_bad_magic = load_wasm_vm(&mut w, &path, &src);
    vm_bad_magic.state_mut().copy_from_slice(&cert_state);

    let bank_cols = [
        "HoloAlder__level0_words",
        "HoloAlder__level1_words",
        "HoloAlder__level2_words",
        "HoloSpruce__level0_words",
        "HoloSpruce__level1_words",
        "HoloSpruce__level2_words",
        "HoloBoulder__level0_words",
        "HoloBoulder__level1_words",
        "HoloBoulder__level2_words",
        "HoloFern__level0_words",
        "HoloFern__level1_words",
        "HoloFern__level2_words",
        "HoloCobble__level0_words",
        "HoloCobble__level1_words",
        "HoloCobble__level2_words",
    ];
    for col in bank_cols {
        // Verify valid WTT2 magic ('WTT2' = 0x32545457 = 844387415) in certified state.
        let w0 = vm.read_field::<i32>(col, 0).unwrap();
        assert_eq!(w0, 0x32545457, "expected WTT2 magic in {col}[0]");
        // Control A: overwrite byte 0 of word 1 (q0) with 13 (> 12).
        let w1 = vm.read_field::<i32>(col, 1).unwrap();
        let bad_w1 = (w1 & !0xff) | 13;
        write_i32_field(&mut vm_bad_shift, col, 1, bad_w1);
        // Control B: corrupt magic word 0 to 0.
        write_i32_field(&mut vm_bad_magic, col, 0, 0);
    }

    let dir = std::env::temp_dir().join(format!("wrela-m7-holo-cert-{}", std::process::id()));
    fs::create_dir_all(&dir).unwrap();
    let terrace_eye = "449,395,1460,115,-80,9,1014";
    let (rgb_cert, _) =
        render_wasm_metal(&path, "gallery", &dir, "holo_cert", &cert_state, terrace_eye);
    let (rgb_bad_shift, _) = render_wasm_metal(
        &path,
        "gallery",
        &dir,
        "holo_bad_shift",
        vm_bad_shift.state(),
        terrace_eye,
    );
    let (rgb_bad_magic, _) = render_wasm_metal(
        &path,
        "gallery",
        &dir,
        "holo_bad_magic",
        vm_bad_magic.state(),
        terrace_eye,
    );

    // Fail-closed exactness: bad-shift and bad-magic MUST produce 100% bit-identical exact fallback!
    assert_eq!(
        rgb_bad_shift, rgb_bad_magic,
        "corrupted shift certificate and corrupted WTT2 magic must fail closed to identical exact fallback"
    );

    // Non-vacuity: certified 3-scale OpticalMera path must actively contribute to rendered pixels!
    let mut holo_changed = 0usize;
    let mut holo_sum_abs = 0u64;
    for (a, b) in rgb_cert.chunks_exact(3).zip(rgb_bad_shift.chunks_exact(3)) {
        let d = (a[0] as i32 - b[0] as i32).abs()
            + (a[1] as i32 - b[1] as i32).abs()
            + (a[2] as i32 - b[2] as i32).abs();
        holo_sum_abs += d as u64;
        if d >= 4 {
            holo_changed += 1;
        }
    }
    println!(
        "[M8 5-asset 3-scale OpticalMera certified vs fail-closed fallback wasm-metal] changed_px={holo_changed}/{} sum_abs={holo_sum_abs}",
        rgb_cert.len() / 3
    );
    assert!(
        holo_changed >= 60 && holo_sum_abs >= 1_000,
        "certified 5-asset 3-scale OpticalMera (HoloAlder/HoloSpruce/HoloBoulder/HoloFern/HoloCobble) must non-vacuously drive Northlight pixels: changed={holo_changed} sum_abs={holo_sum_abs}"
    );

    fs::remove_dir_all(&dir).unwrap();
}

/// Phase 42/43 P0 First-Principles Water Geometry Regression Test:
/// Verifies on the REAL compiled `BrowserWalk` Wasmtime + physical GPU scanout (`deltaLsb==0`, `magenta==0`)
/// using the exact bit-exact `exposure_tick + Valley__dissolved_tannin` water-hit causal probe
/// (read ONLY by `part == 1` `water_return_hdr`, NEVER by `part == 0` terrain!):
/// 1. Exact lake-at-rest static ramp `g=(0,512,0,512), w=(64,0,64,0)`:
///    - At `u=512` (bed=256 > H_wet=64): `water_above == 0` -> ZERO water pixels (`0/2304` changed under probe)!
///    - Over wet basin `u=32` (bed=16 < H_wet=64): real flat lake hit (`>= 500/2304` changed under probe)!
/// 2. Perched wet terrace over lower dry cliff `g=(512,0,512,0), w=(64,0,64,0)`:
///    - At `u=512` (bed=256 < H_wet=576, overhang cancels stock): ZERO floating sheet (`0/2304` changed)!
/// 3. Steep hillside thin rain film `g=(0,512,0,512), w=(2,2,2,2)`:
///    - At `u=512`: thin film suppressed into wet soil (`0/2304` changed, zero specular blob)!
/// 4. Deep water (`w = 160 > 96` — defeats old hardcoded `base_gap < 96` tunneling cutoff!):
///    - Shallow downward ray from `y = 176` (`base_gap = 176 >> 96`) over `g=0, w=160` toward a
///      dry cliff at `g=220` cleanly intersects the `y = 160` free surface BEFORE the cliff (`>= 500` changed)!
#[test]
fn northlight_water_lake_at_rest_perched_cliff_and_deep_water_geometry() {
    let mut w = worker();
    let path = root().join("cartridges/bench_v2/browser_walk.Wrela");
    let src = fs::read(&path).unwrap();
    let mut vm_base = load_wasm_vm(&mut w, &path, &src);
    vm_base.step_v2(500_000_000).unwrap();
    let base_state = vm_base.state().to_vec();

    let dir = std::env::temp_dir().join(format!("wrela-m8-water-geom-{}", std::process::id()));
    fs::create_dir_all(&dir).unwrap();

    // Helper: set a 6x6 cell patch around (col=28, row=57) free of trees/herbs/boulders and
    // fill surface_height + Valley__water according to cell_fn(col, row) -> (g, water).
    let make_pair = |w: &mut OracleWorker,
                     cell_fn: &dyn Fn(usize, usize) -> (i32, i32)|
     -> (Vec<u8>, Vec<u8>) {
        let mut vm_a = load_wasm_vm(w, &path, &src);
        vm_a.state_mut().copy_from_slice(&base_state);
        for row in 54..=61 {
            for col in 25..=32 {
                let idx = row * 64 + col;
                let (g, wt) = cell_fn(col, row);
                write_i32_field(&mut vm_a, "surface_height", idx, g);
                write_i32_field(&mut vm_a, "Valley__water", idx, wt);
                write_i32_field(&mut vm_a, "Valley__tree_cm", idx, 0);
                write_i32_field(&mut vm_a, "Valley__grass", idx, 0);
                write_i32_field(&mut vm_a, "Valley__fern", idx, 0);
                write_i32_field(&mut vm_a, "Valley__sedge", idx, 0);
                write_i32_field(&mut vm_a, "Valley__shrub", idx, 0);
                write_i32_field(&mut vm_a, "Valley__dissolved_tannin", idx, 0);
                write_i32_field(&mut vm_a, "Valley__surface_film", idx, 0);
            }
        }
        write_i32_field(&mut vm_a, "exposure_tick", 0, 17);
        let state_a = vm_a.state().to_vec();

        // Causal water-hit probe: perturb ONLY exposure_tick + Valley__dissolved_tannin!
        // These fields are read EXCLUSIVELY by water_return_hdr (part == 1), NEVER by part == 0 terrain.
        let mut vm_b = load_wasm_vm(w, &path, &src);
        vm_b.state_mut().copy_from_slice(&state_a);
        for row in 54..=61 {
            for col in 25..=32 {
                let idx = row * 64 + col;
                write_i32_field(&mut vm_b, "Valley__dissolved_tannin", idx, 240);
            }
        }
        write_i32_field(&mut vm_b, "exposure_tick", 0, 12345);
        (state_a, vm_b.state().to_vec())
    };

    let count_water_hits = |label: &str, state_a: &[u8], state_b: &[u8], eye: &str| -> usize {
        let (rgb_a, _) = render_wasm_metal(&path, "gallery", &dir, &format!("{label}_a"), state_a, eye);
        let (rgb_b, _) = render_wasm_metal(&path, "gallery", &dir, &format!("{label}_b"), state_b, eye);
        rgb_a
            .chunks_exact(3)
            .zip(rgb_b.chunks_exact(3))
            .filter(|(a, b)| a != b)
            .count()
    };

    // Cell (col=28, row=57): gx0 = 28*1024 = 28672 -> x0 = 563; gz0 = 57*1024 = 58368 -> z0 = 3584.
    // Straight-down camera quaternion (a=724, b=0, c=0, qw=724): center ray shoots straight -Y!
    // At oy = 384 (128 above bed=256), FOV spans u in [384..640], strictly inside dry hillside of ramp!
    let eye_mid_down = "1075,384,3072,724,0,0,724";
    // Over wet side of cell 28 (u = 32 -> gx = 28704 -> x = 595, oy = 180): bed = 16 < H_wet = 64!
    let eye_wet_down = "595,180,3072,724,0,0,724";

    // 1. Exact lake-at-rest static ramp: col<=28 has (g=0, w=64), col>=29 has (g=512, w=0).
    let (ramp_a, ramp_b) = make_pair(&mut w, &|col, _row| {
        if col <= 28 { (0, 64) } else { (512, 0) }
    });
    let ramp_mid_hits = count_water_hits("lake_rest_mid", &ramp_a, &ramp_b, eye_mid_down);
    let ramp_wet_hits = count_water_hits("lake_rest_wet", &ramp_a, &ramp_b, eye_wet_down);
    println!(
        "[M8 water geom] static-ramp u=512 hits={ramp_mid_hits}/2304 (expect 0), u=32 wet hits={ramp_wet_hits}/2304 (expect >=500)"
    );
    assert_eq!(
        ramp_mid_hits, 0,
        "lake-at-rest static ramp g=(0,512,0,512) w=(64,0,64,0) MUST have ZERO water at u=512 (bed=256 > H_wet=64)"
    );
    assert!(
        ramp_wet_hits >= 500,
        "static ramp wet basin (u=32, bed=16 < H_wet=64) must hit real water: got {ramp_wet_hits}"
    );

    // 2. Perched wet terrace over lower dry cliff: col<=28 has (g=512, w=64), col>=29 has (g=0, w=0).
    let (cliff_a, cliff_b) = make_pair(&mut w, &|col, _row| {
        if col <= 28 { (512, 64) } else { (0, 0) }
    });
    let cliff_mid_hits = count_water_hits("perched_cliff_mid", &cliff_a, &cliff_b, eye_mid_down);
    println!(
        "[M8 water geom] perched-cliff u=512 hits={cliff_mid_hits}/2304 (expect 0)"
    );
    assert_eq!(
        cliff_mid_hits, 0,
        "perched wet terrace over lower dry cliff g=(512,0,512,0) w=(64,0,64,0) MUST have ZERO floating water sheet at u=512"
    );

    // 3. Steep hillside thin rain film: col<=28 has (g=0, w=2), col>=29 has (g=512, w=2).
    let (thin_a, thin_b) = make_pair(&mut w, &|col, _row| {
        if col <= 28 { (0, 2) } else { (512, 2) }
    });
    let thin_mid_hits = count_water_hits("steep_thin_film", &thin_a, &thin_b, eye_mid_down);
    println!(
        "[M8 water geom] steep thin-film u=512 hits={thin_mid_hits}/2304 (expect 0)"
    );
    assert_eq!(
        thin_mid_hits, 0,
        "steep hillside thin rain film (w=2, slope=512) MUST render as wet earth, not open water"
    );

    // 4. Deep water (w = 160 > 96): flat basin g=0, w=160 for row>=57, dry wall g=240, w=0 for row<=56.
    // Camera at y=184 (only 24 units above the y=160 water surface, 184 units above bed=0 -> base_gap >> 96!)
    // looking north (+Z, toward smaller row) pitched slightly down (a=220, qw=1000 -> dy/dz ~ -0.46):
    // ray reaches y=160 within ~52 units over the deep basin (row=57) BEFORE the dry cliff at row=56!
    // Old hardcoded `base_gap < 96` skipped the y=160 surface completely and tunneled into the cliff!
    let (deep_a, deep_b) = make_pair(&mut w, &|_col, row| {
        if row >= 57 { (0, 160) } else { (240, 0) }
    });
    let eye_deep_oblique = "563,184,3320,220,0,0,1000";
    let deep_hits = count_water_hits("deep_water_160", &deep_a, &deep_b, eye_deep_oblique);
    println!(
        "[M8 water geom] deep-water (w=160 > 96, base_gap=184) oblique hits={deep_hits}/2304 (expect >=500)"
    );
    assert!(
        deep_hits >= 500,
        "deep water (w=160 > 96) MUST hit the y=160 free surface without tunneling: got {deep_hits}"
    );

    fs::remove_dir_all(&dir).unwrap();
}
