//! Phase 40 §3.6 Physical Knowledge Artifacts, 3D Gutenberg Library + cold_bank
//! `gutenberg_pack`, 3D CC0 Museum, 2D WaveCanvas Gallery, 3D Conserved Games &
//! Procedural Puzzle Slates, and mJ-Powered Mechanical Proof-Checker Desk.
use std::path::{Path, PathBuf};
use wrela_cli::inspect::verify_tiled;
use wrela_flash::gutenberg_pack::{
    CopyrightLicense, GutenbergCatalog, GutenbergError, LibraryAccessPolicy, LibraryPager,
    SEALED_EVAL_ZONE, ShelfAddress, SourceVolume, WAVE_CANVAS_MAX_BYTES, WaveCanvasKind,
    WaveCanvasSlab, pack_library_to_cold_bank,
};
use wrela_flash::{FLASH_SLAB_MIN_BYTES, NvmeSlabStore};
use wrela_gpu::{GpuContext, WrelaGpuSession};
use wrela_host::{CartridgeManifest, WrelaHost};
use wrela_tune::oracle::{Operation, OracleClient, OracleWorker};
use wrela_tune::world::World;

fn worker() -> OracleWorker {
    let worker =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../spec/.lake/build/bin/wrela-oracle");
    OracleClient::discover(Some(&worker))
        .unwrap()
        .spawn_worker()
        .unwrap()
}

fn anchor_path() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../cartridges/bench_v2/phase40_simulacrum.Wrela")
}

fn link(worker: &mut OracleWorker, src: &str) -> Vec<u8> {
    let linked = worker.link_file(&anchor_path(), src.as_bytes()).unwrap();
    assert!(linked.accepted, "oracle rejected cartridge: {}", linked.metadata);
    linked.artifact
}

/// Runs all 6 execution paths (Typed, ParIR, AuditWasm, Wasmtime, WGSL, Two-Step SRAM WGSL).
/// Delegates directly to `verify_tiled` when a physical GPU (e.g. Apple M4 Metal) is present,
/// and executes the identical 6-path comparison on Vulkan llvmpipe on headless CPU cloud VMs.
fn verify_all_paths(
    w: &mut OracleWorker,
    bytes: &[u8],
    ticks: u32,
    device: &mut Option<GpuContext>,
    mut observe: impl FnMut(u32, &World<'_>) -> Result<(), String>,
) -> serde_json::Value {
    assert_eq!(ticks % 2, 0, "two-step SRAM verification needs even ticks");
    if device.is_none() {
        *device = Some(GpuContext::acquire().expect("GPU/Vulkan adapter required"));
    }
    let is_physical = matches!(
        device.as_ref().unwrap().info.device_type.as_str(),
        "IntegratedGpu" | "DiscreteGpu"
    );
    if is_physical {
        return verify_tiled(w, bytes, ticks, device, observe).unwrap();
    }
    let ctx = device.as_ref().unwrap().clone();
    let abi = w.request(Operation::Inspect, bytes, "abi").unwrap();
    assert!(abi.accepted, "abi failed: {}", abi.metadata);
    let wasm = w.request(Operation::Inspect, bytes, "wasm").unwrap();
    assert!(wasm.accepted, "wasm failed: {}", wasm.metadata);
    let wgsl = w.request(Operation::Inspect, bytes, "wgsl").unwrap();
    assert!(wgsl.accepted, "wgsl failed: {}", wgsl.metadata);
    let sram = w.request(Operation::Inspect, bytes, "sram").unwrap();
    assert!(
        sram.accepted && sram.metadata["stepsPerDispatch"] == 2,
        "two-step SRAM lowering failed: {}",
        sram.metadata
    );
    let mut world = World::load_checked(w, bytes).unwrap();
    let manifest = || CartridgeManifest::parse(&abi.metadata).unwrap();
    let host = WrelaHost::with_layout(world.manifest.layout().into()).unwrap();
    let mut cpu = host
        .instantiate_cartridge(&wasm.artifact, &wasm.metadata, manifest())
        .unwrap();
    let mut gpu = WrelaGpuSession::new(
        ctx.clone(),
        std::str::from_utf8(&wgsl.artifact).unwrap(),
        &wgsl.metadata,
        manifest(),
    )
    .unwrap();
    let mut tile = WrelaGpuSession::new(
        ctx,
        std::str::from_utf8(&sram.artifact).unwrap(),
        &sram.metadata,
        manifest(),
    )
    .unwrap();
    cpu.state_mut().copy_from_slice(world.state());
    cpu.input_mut().copy_from_slice(world.input());
    cpu.output_mut().copy_from_slice(world.output());
    gpu.write_frame(world.state(), world.input(), world.output())
        .unwrap();
    tile.write_frame(world.state(), world.input(), world.output())
        .unwrap();

    observe(0, &world).unwrap();
    let mut last_report = serde_json::Value::Null;
    for step in 1..=ticks {
        last_report = world.cross_check(1).unwrap().clone();
        cpu.step_v2(u64::MAX).unwrap();
        gpu.run(1);
        assert_eq!(cpu.state(), world.state(), "Wasmtime diverged at tick {step}");
        assert_eq!(
            gpu.read_state().unwrap().as_slice(),
            world.state(),
            "WGSL diverged at tick {step}"
        );
        if step % 2 == 0 {
            tile.run(1);
            assert_eq!(
                tile.read_state().unwrap().as_slice(),
                world.state(),
                "Two-step SRAM WGSL diverged at tick {step}"
            );
        }
        observe(step, &world).unwrap();
    }
    let mut report = last_report;
    report["verified"] = serde_json::json!([
        "Typed",
        "ParIR",
        "AuditWasm",
        "Wasmtime",
        "WGSL-Vulkan",
        "SRAM-WGSL-Vulkan"
    ]);
    report
}

const KNOWLEDGE_WORLD: &str = r#"
import "std/knowledge.Wrela" as Know;

world KnowledgeFixture {
  index Slot = fin(40);
  clock fast = @1x;

  field initialized[Slot] : i32 = 0 @world;
  field elapsed[Slot] : i32 = 0 @world;
  field prop_mass[Slot] : i32 = 0 @world;
  field prop_energy[Slot] : i32 = 0 @world;
  field init_mass[Slot] : i32 = 0 @world;
  field init_energy[Slot] : i32 = 0 @world;
  field insert_ok[Slot] : i32 = 0 @world;
  field scroll_glyph[Slot] : i32 = 0 @world;
  field emitted_glyph[Slot] : i32 = 0 @world;
  field pend_period[Slot] : i32 = 0 @world;
  field prism_disp[Slot] : i32 = 0 @world;
  field incline_f[Slot] : i32 = 0 @world;

  dynamics update @fast (locality: 0, rewind: none) {
    for c: Slot {
      let i = to_i32(c);
      let start = initialized[c] == 0;
      let tick = elapsed[c];
      let can_ins = Know__demo_insert_allowed(tick, i);
      let m = if start && can_ins != 0 { Know__demo_prop_mass(i) } else { prop_mass[c] };
      let e = if start && can_ins != 0 { Know__demo_prop_energy_mj(i) } else { prop_energy[c] };

      // Simulate power loss on ticks 2..3 (power_present = 0); passive WaveScroll persists at E_comp == 0!
      let pwr = if tick == 2 || tick == 3 { 0 } else { 1 };
      let raw_g = if start { 13579 + i * 17 } else { scroll_glyph[c] };
      let persisted = Know__passive_persist_glyph(raw_g, pwr, 1);

      // Slot 37: valid zoom=1, cheb=3, unoccluded -> emits glyph
      // Slot 38: zoom=2, cheb=4, occluded=1 (stone wall!) -> 0
      // Slot 39: zoom=1, cheb=5 (out of range!) -> 0
      // Slot 0 : zoom=0 (no optical zoom!) -> 0
      let zoom = if i == 0 { 0 } else { if i == 38 { 2 } else { 1 } };
      let dx = if i == 39 { 5 } else { if i == 38 { 4 } else { 3 } };
      let occ = if i == 38 { 1 } else { 0 };
      let em = Know__glyph_emit_8d(persisted, zoom, dx, 0, 0, occ);

      store prop_mass[c] = m;
      store prop_energy[c] = e - Know__passive_power_cost_mj();
      store init_mass[c] = if start { m } else { init_mass[c] };
      store init_energy[c] = if start { e } else { init_energy[c] };
      store insert_ok[c] = can_ins;
      store scroll_glyph[c] = persisted;
      store emitted_glyph[c] = em;
      store pend_period[c] = Know__pendulum_period_q10(100, 10);
      store prism_disp[c] = Know__prism_dispersion_arcmin(384, 45, if i == 38 { 0 } else { 1 });
      store incline_f[c] = Know__inclined_plane_force(100, 10, 3, 4);
      store initialized[c] = 1;
      store elapsed[c] = tick + 1;
    }
  }

  law demos_conserved @fast {
    reduce(+, 0, for c: Slot => abs(prop_mass[c] - init_mass[c]) + abs(prop_energy[c] - init_energy[c])) == 0;
  }
}
"#;

#[test]
fn knowledge_wavescroll_power_loss_glyph_gating_and_37_demo_props() {
    let mut w = worker();
    let mut device = None;
    let bytes = link(&mut w, KNOWLEDGE_WORLD);

    let report = verify_all_paths(&mut w, &bytes, 6, &mut device, |tick, world| {
        let r = |f: &str, i: usize| world.read_field::<i32>(f, i).unwrap();
        if tick == 0 {
            return Ok(());
        }
        if tick == 1 {
            // Exactly 37 conserved demo props admitted at tick == 0; slots 37..39 rejected
            for i in 0..37 {
                assert_eq!(r("insert_ok", i), 1, "demo {i} must insert at tick 0");
                assert!(r("prop_mass", i) > 0 && r("prop_energy", i) > 0);
            }
            for i in 37..40 {
                assert_eq!(r("insert_ok", i), 0, "slot {i} beyond 37 demos must not insert");
                assert_eq!(r("prop_mass", i), 0);
            }
        } else {
            // No post-init insertion allowed after tick 0!
            assert_eq!(r("insert_ok", 0), 0);
            assert_eq!(r("insert_ok", 36), 0);
        }
        // Passive WaveScroll persists verbatim across power loss (ticks 2..3) & after recovery
        assert_eq!(r("scroll_glyph", 37), 13579 + 37 * 17);
        // Authorized glyph emission: zoom in {1,2}, cheb <= 4, !is_occluded
        assert_eq!(r("emitted_glyph", 37), 13579 + 37 * 17, "valid optical zoom + range + LOS");
        assert_eq!(r("emitted_glyph", 0), 0, "zoom=0 must not emit glyph");
        assert_eq!(r("emitted_glyph", 38), 0, "occluded scroll must emit 0");
        assert_eq!(r("emitted_glyph", 39), 0, "out-of-range cheb=5 scroll must emit 0");
        // Study-wing physical instruments
        assert!(r("pend_period", 0) > 15);
        assert!(r("prism_disp", 0) > 0);
        assert_eq!(r("prism_disp", 38), 0, "broken prism yields 0 dispersion");
        assert_eq!(r("incline_f", 0), 600, "100*10*(3/5) = 600 mN");
        Ok(())
    });
    assert_eq!(report["lawViolation"], false);
    assert_eq!(report["verified"].as_array().unwrap().len(), 6);
}

#[test]
fn library_3d_gutenberg_pack_e4_zone15_isolation_and_128mb_ram_cap() {
    let base_dir = std::env::temp_dir().join(format!(
        "wrela_phase40_artifacts_lib_{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&base_dir);
    let slab_dir = base_dir.join("slabs");
    let manifest_path = base_dir.join("library.wcat");

    // 1) Pack 1,024 copyright-open volumes (960 open in Zones 0..=14 + 64 sealed in Zone 15)
    let mut vols = Vec::with_capacity(1024);
    for id in 0..1024u32 {
        let zone = if id < 960 { (id % 15) as u8 } else { SEALED_EVAL_ZONE };
        let prefix = if zone == SEALED_EVAL_ZONE { "sealedwing" } else { "openarchive" };
        vols.push(SourceVolume {
            volume_id: id,
            title: format!("Gutenberg Volume {id}"),
            license: CopyrightLicense::PublicDomainGutenberg,
            address: ShelfAddress {
                zone,
                aisle: (id / 64) as u16,
                shelf: ((id / 8) % 8) as u8,
                slot: (id % 8) as u8,
            },
            representative_full_work: id % 100 == 0,
            pages: vec![
                format!("{prefix} book{id} p0 w1_{id} w2_{id} w3_{id} w4_{id} w5_{id} w6_{id} w7_{id}"),
                format!("{prefix} book{id} p1 q1_{id} q2_{id} q3_{id} q4_{id} q5_{id} q6_{id} q7_{id}"),
            ],
        });
    }
    let catalog = {
        let mut store = NvmeSlabStore::open(&slab_dir).unwrap();
        let c = pack_library_to_cold_bank(&vols, &mut store, FLASH_SLAB_MIN_BYTES).unwrap();
        c.persist_atomic(&manifest_path).unwrap();
        c
    };
    assert_eq!(catalog.e4_receipt.intersecting_windows, 0);

    // 2) Power-loss reopen + bounded-RAM lazy streaming (128 KB << 128 MB ceiling)
    let reloaded = GutenbergCatalog::load(&manifest_path).unwrap();
    let store = NvmeSlabStore::open(&slab_dir).unwrap();
    let mut pager = LibraryPager::new(
        reloaded,
        LibraryAccessPolicy {
            allow_sealed_zone15: false,
            max_open_volumes: 4,
            ram_cap_bytes: 128 * 1024,
        },
    )
    .unwrap();
    let open_entry = pager.catalog().find(42).unwrap().clone();
    let sealed_entry = pager.catalog().find(1000).unwrap().clone();
    assert_eq!(pager.read_page(42, 1, &store).unwrap(), vols[42].pages[1]);
    assert!(matches!(
        pager.read_page(1000, 0, &store),
        Err(GutenbergError::SealedZoneDenied { volume_id: 1000, zone: 15 })
    ));
    assert!(pager.peak_resident_bytes <= 128 * 1024);

    // 3) Bind the packed cold-bank glyph words directly into Wrela `std/library_3d.Wrela` across 6 paths!
    let open_glyph = open_entry.glyph_word;
    let sealed_glyph = sealed_entry.glyph_word;
    let src = format!(
        r#"
import "std/library_3d.Wrela" as Lib;

world LibraryWingFixture {{
  index Reader = fin(4);
  clock fast = @1x;
  field read_glyph[Reader] : i32 = 0 @world;
  field open_ok[Reader] : i32 = 0 @world;
  field zone_out[Reader] : i32 = 0 @world;

  dynamics read_shelves @fast (locality: 0, rewind: none) {{
    for r: Reader {{
      let i = to_i32(r);
      // Reader 0: open volume 42 (Zone 0), licensed, zoom=1, cheb=2, unoccluded -> open_glyph
      // Reader 1: sealed volume 9600 (Zone 15), eval_unlocked=0 -> 0 (E4 isolation!)
      // Reader 2: sealed volume 9600 (Zone 15), eval_unlocked=1, unoccluded -> sealed_glyph
      // Reader 3: unlicensed volume 42 (license_ok=0) -> 0
      let vol = if i == 0 || i == 3 {{ 42 }} else {{ 9600 }};
      let glyph = if i == 0 || i == 3 {{ {open_glyph} }} else {{ {sealed_glyph} }};
      let lic = if i == 3 {{ 0 }} else {{ 1 }};
      let eval_ok = if i == 2 {{ 1 }} else {{ 0 }};
      store zone_out[r] = Lib__volume_zone(vol);
      store read_glyph[r] = Lib__shelf_brick_read_8d(glyph, vol, lic, eval_ok, 1, 2, 0, 0, 0);
      store open_ok[r] = Lib__open_volume_allowed(if i == 3 {{ 64 }} else {{ 4 }}, 64, 65536, if i == 1 {{ 70000 }} else {{ 256 }});
    }}
  }}
}}
"#
    );

    let mut w = worker();
    let mut device = None;
    let bytes = link(&mut w, &src);
    let report = verify_all_paths(&mut w, &bytes, 2, &mut device, |tick, world| {
        if tick == 1 {
            let r = |f: &str, i: usize| world.read_field::<i32>(f, i).unwrap();
            assert_eq!(r("zone_out", 0), 0);
            assert_eq!(r("zone_out", 1), 15);
            assert_eq!(r("read_glyph", 0), open_glyph);
            assert_eq!(r("read_glyph", 1), 0, "Zone 15 sealed when eval_unlocked=0");
            assert_eq!(r("read_glyph", 2), sealed_glyph, "Zone 15 readable when authorized");
            assert_eq!(r("read_glyph", 3), 0, "unlicensed volume must be blocked");
            assert_eq!(r("open_ok", 0), 1);
            assert_eq!(r("open_ok", 1), 0, "exceeding 128 MB RAM cap must be rejected");
            assert_eq!(r("open_ok", 3), 0, "exceeding max_open_volumes must be rejected");
        }
        Ok(())
    });
    assert_eq!(report["verified"].as_array().unwrap().len(), 6);
    let _ = std::fs::remove_dir_all(&base_dir);
}

const MUSEUM_GALLERY_WORLD: &str = r#"
import "std/museum_3d.Wrela" as Mus;
import "std/gallery_2d.Wrela" as Gal;

world MuseumGalleryFixture {
  index Item = fin(8);
  clock fast = @1x;

  field sdf_inside[Item] : i32 = 0 @world;
  field sdf_outside[Item] : i32 = 0 @world;
  field tap_wave[Item] : i32 = 0 @world;
  field opt_slot[Item] : i32 = 0 @world;
  field plaque[Item] : i32 = 0 @world;
  field modality[Item] : i32 = 0 @world;
  field canvas_obs[Item] : i32 = 0 @world;
  field slate_marks[Item] : i32 = 0 @world;
  field energy_pool[Item] : i32 = 10 @world;
  field heat_mj[Item] : i32 = 0 @world;

  dynamics inspect_wings @fast (locality: 0, rewind: none) {
    for k: Item {
      let i = to_i32(k);
      // Museum artifacts: 0=tool(CC0_Smithsonian), 4=fossil(CC0_PolyHaven), 8=vessel(CC0), 12=instrument(CC0), 16=device(Restricted=3!)
      let art = i * 4;
      let lic = if i == 4 { 3 } else { if (i & 1) == 0 { 1 } else { 2 } };
      // Vessel (art=8) is hollow: (0,0,0) is INSIDE hollow cavity (>0), while wall (72,0,0) is solid (<0)!
      let sx = if art == 8 { 72 } else { 0 };
      store sdf_inside[k] = Mus__artifact_sdf_mm(art, sx, 0, 0);
      store sdf_outside[k] = Mus__artifact_sdf_mm(art, 500, 500, 500);
      store tap_wave[k] = Mus__artifact_tap_wave_8d(art, lic, if i == 5 { 0 } else { 16 });
      store opt_slot[k] = Mus__artifact_optical_slot(art, lic);
      store plaque[k] = Mus__artifact_plaque_8d(art, lic, 24680 + i, 1, 2, 0, 0, if i == 3 { 1 } else { 0 });

      // Gallery 2D multi-modal cues:
      // 0: 3D Witnessed (depth_span=40, flat_contact=0) -> 1
      // 1: 2D DepictedIn photo (depth_span=0, flat_contact=1, contrast=80, conflict=0) -> 2
      // 2: 2D Impossible geometry (depth_span=0, flat_contact=1, contrast=80, conflict=1) -> 3
      // 3: Blank uninformative slate (depth_span=0, flat_contact=1, contrast=4, conflict=0) -> 0
      let dspan = if i == 0 { 40 } else { 0 };
      let flat = if i == 0 { 0 } else { 1 };
      let cont = if i == 3 { 4 } else { 80 };
      let conf = if i == 2 { 1 } else { 0 };
      store modality[k] = Gal__modality_from_senses(dspan, flat, cont, conf);
      store canvas_obs[k] = Gal__canvas_observe_8d(9999, if i == 4 { 0 } else { 1 }, 2048, 1, 2, 0, 0, 0);

      // Paid drawing onto blank drawable slate on item 3 (costs 2 mJ -> heat, persists passively after!)
      let do_draw = i == 3 && slate_marks[k] == 0 && energy_pool[k] >= Gal__slate_draw_cost_mj();
      let spent = if do_draw { Gal__slate_draw_cost_mj() } else { 0 };
      let next_m = if do_draw {
        Gal__slate_apply_stroke(slate_marks[k], 5, spent, 1, 1)
      } else { slate_marks[k] };
      store slate_marks[k] = next_m;
      store energy_pool[k] = energy_pool[k] - spent;
      store heat_mj[k] = heat_mj[k] + spent;
    }
  }

  law gallery_energy_closed @fast {
    reduce(+, 0, for k: Item => energy_pool[k] + heat_mj[k] - 10) == 0;
  }
}
"#;

#[test]
fn museum_3d_cc0_licensing_sdf_acoustics_and_gallery_2d_modality_cues() {
    // 1) Verify cold_bank WaveCanvasSlab <= 4 KB & power-loss persistence
    let dim = 16usize;
    let mut pixels = vec![0i32; dim * dim];
    for r in 0..dim {
        for c in 0..dim {
            pixels[r * dim + c] = if (r + c) & 4 == 0 { 220 } else { 30 };
        }
    }
    let slab = WaveCanvasSlab::fit_from_pixels(
        1,
        WaveCanvasKind::AbstractImpossible,
        CopyrightLicense::Cc0Photo,
        None,
        dim,
        &pixels,
        40,
    )
    .unwrap();
    let encoded = slab.to_bytes();
    assert!(encoded.len() <= WAVE_CANVAS_MAX_BYTES);
    assert_eq!(WaveCanvasSlab::from_bytes(&encoded).unwrap(), slab);

    // 2) Verify Wrela Museum3D + Gallery2D across all 6 paths
    let mut w = worker();
    let mut device = None;
    let bytes = link(&mut w, MUSEUM_GALLERY_WORLD);
    let report = verify_all_paths(&mut w, &bytes, 4, &mut device, |tick, world| {
        if tick == 0 {
            return Ok(());
        }
        let r = |f: &str, i: usize| world.read_field::<i32>(f, i).unwrap();
        // Admitted CC0 artifacts (0..3) have valid SDF inside < 0, outside > 0, valid OpticalTT slot, nonzero 8D tap wave
        for i in 0..4 {
            assert!(r("sdf_inside", i) < 0, "artifact {i} interior must be negative SDF");
            assert!(r("sdf_outside", i) > 0, "artifact {i} exterior must be positive SDF");
            assert!(r("opt_slot", i) >= 100);
            assert_ne!(r("tap_wave", i), 0);
        }
        // Item 3 plaque is occluded -> 0; Item 0 plaque unoccluded -> emitted!
        assert_eq!(r("plaque", 0), 24680);
        assert_eq!(r("plaque", 3), 0, "occluded museum plaque must emit 0");
        // Item 4 is Restricted license (3) -> fail-closed across slot, tap, plaque, and gallery canvas!
        assert_eq!(r("opt_slot", 4), -1, "restricted museum item rejected");
        assert_eq!(r("tap_wave", 4), 0, "restricted museum tap rejected");
        assert_eq!(r("plaque", 4), 0, "restricted museum plaque rejected");
        assert_eq!(r("canvas_obs", 4), 0, "unlicensed gallery canvas rejected");
        // Multi-modal Witnessed (1) vs DepictedIn (2) vs Contradiction (3) vs Blank (0)
        assert_eq!(r("modality", 0), 1);
        assert_eq!(r("modality", 1), 2);
        assert_eq!(r("modality", 2), 3);
        assert_eq!(r("modality", 3), 0);
        // Paid drawing onto blank slate persisted at E_comp == 0 after tick 1
        assert_eq!(r("slate_marks", 3), 1 << 5);
        assert_eq!(r("energy_pool", 3), 8);
        assert_eq!(r("heat_mj", 3), 2);
        Ok(())
    });
    assert_eq!(report["lawViolation"], false);
    assert_eq!(report["verified"].as_array().unwrap().len(), 6);
}

const GAMES_WORLD: &str = r#"
import "std/games_3d.Wrela" as Games;

world GamesFixture {
  index Table = fin(6);
  clock fast = @1x;

  field initialized[Table] : i32 = 0 @world;
  field src_pieces[Table] : i32 = 0 @world;
  field dst_pieces[Table] : i32 = 0 @world;
  field init_pieces[Table] : i32 = 0 @world;
  field card_front[Table] : i32 = 0 @world;
  field card_back[Table] : i32 = 0 @world;
  field card_occluded[Table] : i32 = 0 @world;
  field die_face[Table] : i32 = 1 @world;
  field lo_grid[Table] : i32 = 0 @world;
  field soko_crates[Table] : i32 = 0 @world;
  field ca_row[Table] : i32 = 0 @world;
  field elapsed[Table] : i32 = 0 @world;

  dynamics play @fast (locality: 0, rewind: none) {
    for t: Table {
      let i = to_i32(t);
      let start = initialized[t] == 0;
      let tick = elapsed[t];
      let base_p = Games__tabletop_piece_count(i);
      let sp = if start { base_p } else { src_pieces[t] };
      let dp = if start { 0 } else { dst_pieces[t] };
      let moved = Games__physical_token_transfer(sp, 1, 1);

      // Single-sided WaveCanvas card privacy: card normal = (0, +1)
      // front viewer at (0,0,+2) -> visible; back viewer at (0,0,-2) -> 0; occluded front viewer -> 0!
      store card_front[t] = Games__single_sided_face_8d(7777, 0, 1, 0, 0, 2, 1, 0);
      store card_back[t] = Games__single_sided_face_8d(7777, 0, 1, 0, 0, -2, 1, 0);
      store card_occluded[t] = Games__single_sided_face_8d(7777, 0, 1, 0, 0, 2, 1, 1);

      store src_pieces[t] = sp - moved;
      store dst_pieces[t] = dp + moved;
      store init_pieces[t] = if start { base_p } else { init_pieces[t] };
      store die_face[t] = Games__die_roll_face(die_face[t], 3, 1);

      // Lights Out: toggle (1,1) twice across ticks 0 and 1 -> returns to 0!
      let cur_lo = if start { 0 } else { lo_grid[t] };
      store lo_grid[t] = if tick < 2 { Games__lights_out_step(cur_lo, 1, 1, 1) } else { cur_lo };

      // Sokoban: crate at (1,1) = bit 5; tick 0 pushes right from (0,1) -> crate moves to (2,1) = bit 6;
      // tick 1 attempts push into wall at (3,1) = bit 7 -> blocked cleanly, crate stays at bit 6!
      let cur_sk = if start { 32 } else { soko_crates[t] };
      let px = if tick == 0 { 0 } else { 1 };
      store soko_crates[t] = if tick < 2 {
        Games__sokoban_push_crates(cur_sk, 128, px, 1, 1, 0, 1)
      } else { cur_sk };

      // Rule 110 (rule_byte = 110) on Table 0 and peer-authored Rule 90 (rule_byte = 90) on Table 1
      let cur_ca = if start { 16 } else { ca_row[t] };
      let rule = if i == 1 { 90 } else { 110 };
      store ca_row[t] = Games__ca_row_step(cur_ca, rule, 1);

      store initialized[t] = 1;
      store elapsed[t] = tick + 1;
    }
  }

  law pieces_conserved @fast {
    reduce(+, 0, for t: Table => abs(src_pieces[t] + dst_pieces[t] - init_pieces[t])) == 0;
  }
}
"#;

#[test]
fn games_3d_conserved_tabletop_los_privacy_and_puzzle_slates() {
    let mut w = worker();
    let mut device = None;
    let bytes = link(&mut w, GAMES_WORLD);

    let report = verify_all_paths(&mut w, &bytes, 4, &mut device, |tick, world| {
        if tick == 0 {
            return Ok(());
        }
        let r = |f: &str, i: usize| world.read_field::<i32>(f, i).unwrap();
        // Verify conserved piece counts for all 6 tabletop sets (Chess 32, Go 361, Scrabble 100, Mancala 48, Dice 2, Cards 52)
        for (i, total) in [(0, 32), (1, 361), (2, 100), (3, 48), (4, 2), (5, 52)] {
            assert_eq!(r("src_pieces", i) + r("dst_pieces", i), total);
        }
        // Single-sided WaveCanvas card privacy via 3D LOS + facing normal (zero telepathy!)
        assert_eq!(r("card_front", 5), 7777);
        assert_eq!(r("card_back", 5), 0, "viewer behind card must see blank back");
        assert_eq!(r("card_occluded", 5), 0, "occluded front viewer must see 0");
        // Die roll stays strictly in 1..=6
        let df = r("die_face", 4);
        assert!((1..=6).contains(&df));
        // Lights Out involution: tick 1 toggled cross (nonzero), tick 2 toggled back to 0!
        if tick == 1 {
            assert_ne!(r("lo_grid", 0), 0);
            // Sokoban moved crate from bit 5 (32) -> bit 6 (64), popcount conserved == 1
            assert_eq!(r("soko_crates", 0), 64);
            assert_eq!((r("soko_crates", 0) as u32).count_ones(), 1);
            // Rule 110 on bit 4 (0b0001_0000): bit 3 pat=(0,0,1)->1, bit 4 pat=(0,1,0)->1, bit 5 pat=(1,0,0)->0 => bits 3|4 = 24!
            assert_eq!(r("ca_row", 0), 24);
            // Peer-authored Rule 90 (XOR neighbors) on bit 4: bit 3->1, bit 4->0, bit 5->1 => bits 3|5 = 40!
            assert_eq!(r("ca_row", 1), 40);
        }
        if tick == 2 {
            assert_eq!(r("lo_grid", 0), 0, "Lights Out double toggle must invert cleanly");
            // Wall at bit 7 blocked second push -> crate stays at bit 6 (64)
            assert_eq!(r("soko_crates", 0), 64);
        }
        Ok(())
    });
    assert_eq!(report["lawViolation"], false);
    assert_eq!(report["verified"].as_array().unwrap().len(), 6);
}

const PROOF_DESK_WORLD: &str = r#"
import "std/knowledge.Wrela" as Know;

world ProofDeskFixture {
  index Case = fin(14);
  clock fast = @1x;

  field work_pool[Case] : i32 = 24 @world;
  field heat_mj[Case] : i32 = 0 @world;
  field acoustic_mj[Case] : i32 = 0 @world;
  field verdict[Case] : i32 = 0 @world;
  field wave_8d[Case] : i32 = 0 @world;

  dynamics check_scrolls @fast (locality: 0, rewind: none) {
    for c: Case {
      let i = to_i32(c);
      // Case 0: UNPAID (paid=4 < 12) -> 0
      // Case 1: VALID arithmetic (7 + 5 == 12) -> 1 (chime)
      // Case 2: MISMATCH arithmetic (7 + 5 == 13) -> 2 (thud)
      // Case 3: VALID 8-bit circuit summary (truth 150 == 150, gates 3 < 5) -> 1 (chime)
      // Case 4: MISMATCH circuit (truth 150 != 151, gates 3 < 5) -> 2 (thud)
      // Case 5: UNSUPPORTED claim kind 99 -> 3 (neutral click)
      // 6/7: signed sum wrap can match bits but not the claimed integer.
      // 8: exact multiple despite a difference wider than i32.
      // 9: a product wrapping to zero is not a proof.
      // 10/11: matching negative Euclidean quotient with matching/different remainders.
      // 12: out-of-domain "equal" truth tables are not valid 8-bit summaries.
      // 13: zero modulus is invalid.
      let avail_mj = if i == 0 { 4 } else { min(work_pool[c], Know__proof_desk_cost_mj()) };
      let kind = if i == 3 || i == 4 || i == 12 { 3 } else {
        if i == 5 { 99 } else { if i >= 8 { 2 } else { 1 } }
      };
      let la = match i {
        3 => 150; 4 => 150; 6 => 2147483647; 7 => -2147483647 - 1;
        8 => 2147483647; 9 => 0; 10 => -7; 11 => -7; 12 => 256; 13 => 0;
        _ => 7;
      };
      let lb = match i {
        6 => 1; 7 => -1; 8 => 2; 9 => 4; 10 => 3; 11 => 3; 13 => 0;
        _ => 5;
      };
      let rv = match i {
        2 => 13; 3 => 150; 4 => 151; 6 => -2147483647 - 1; 7 => 2147483647;
        8 => -2147483647; 9 => 0; 10 => 2; 11 => 1; 12 => 256; 13 => 0;
        _ => 12;
      };
      let wit = match i {
        3 => 3; 4 => 3; 8 => 2147483647; 9 => 1073741824;
        10 => -3; 11 => -3; 12 => 3; _ => 0;
      };

      let v = Know__proof_desk_verify(avail_mj, kind, la, lb, rv, wit);
      let spent = if v != 0 { Know__proof_desk_cost_mj() } else { 0 };
      let ac = Know__proof_desk_acoustic_mj(v);
      let ht = spent - ac;

      store work_pool[c] = work_pool[c] - spent;
      store acoustic_mj[c] = acoustic_mj[c] + ac;
      store heat_mj[c] = heat_mj[c] + ht;
      store verdict[c] = v;
      store wave_8d[c] = Know__proof_desk_acoustic_8d(v);
    }
  }

  law desk_energy_closed @fast {
    reduce(+, 0, for c: Case => (work_pool[c] + acoustic_mj[c] + heat_mj[c]) - 24) == 0;
  }
}
"#;

#[test]
fn proof_desk_paid_energy_conservation_valid_mismatch_unsupported_and_negative_controls() {
    let mut w = worker();
    let mut device = None;
    let bytes = link(&mut w, PROOF_DESK_WORLD);

    let report = verify_all_paths(&mut w, &bytes, 2, &mut device, |tick, world| {
        if tick == 1 {
            let r = |f: &str, i: usize| world.read_field::<i32>(f, i).unwrap();
            assert_eq!(r("verdict", 0), 0, "unpaid desk must not actuate");
            assert_eq!(r("wave_8d", 0), 0);
            assert_eq!(r("work_pool", 0), 24);

            assert_eq!(r("verdict", 1), 1, "valid arithmetic -> VALID chime");
            assert_eq!(r("verdict", 2), 2, "wrong arithmetic -> MISMATCH thud");
            assert_eq!(r("verdict", 3), 1, "matching 8-bit circuit summaries -> VALID chime");
            assert_eq!(r("verdict", 4), 2, "wrong circuit truth table -> MISMATCH thud");
            assert_eq!(r("verdict", 5), 3, "unknown fragment -> UNSUPPORTED click");

            let extra = [2, 2, 1, 2, 1, 2, 2, 2];
            for (case, expected) in (6..14).zip(extra) {
                assert_eq!(r("verdict", case), expected, "proof-desk case {case}");
                assert_eq!(r("work_pool", case), 12, "case {case} must still pay");
            }

            // Distinct physical 8D acoustic signatures for chime vs thud vs click (zero answer hints!)
            let chime = r("wave_8d", 1);
            let thud = r("wave_8d", 2);
            let click = r("wave_8d", 5);
            assert_eq!(chime, r("wave_8d", 3), "same VALID chime carries zero answer hint");
            assert_eq!(thud, r("wave_8d", 4), "same MISMATCH thud carries zero answer hint");
            assert!(chime != 0 && thud != 0 && click != 0);
            assert!(chime != thud && chime != click && thud != click);
        }
        Ok(())
    });
    assert_eq!(report["lawViolation"], false);
    assert_eq!(report["verified"].as_array().unwrap().len(), 6);

    // Negative control: free proof verification (forgetting to debit work_pool) trips desk_energy_closed!
    let free_desk = PROOF_DESK_WORLD.replace(
        "store work_pool[c] = work_pool[c] - spent;",
        "store work_pool[c] = work_pool[c];",
    );
    assert_ne!(free_desk, PROOF_DESK_WORLD);
    let bad_bytes = link(&mut w, &free_desk);
    let bad = verify_all_paths(&mut w, &bad_bytes, 2, &mut device, |_, _| Ok(()));
    assert_eq!(bad["lawViolation"], true);
    assert_eq!(bad["lawMonitor"]["desk_energy_closed"]["firstFailedStep"], 1);
}
