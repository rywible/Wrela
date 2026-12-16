//! Phase 43 Integrated World Persistence & Subsystems Test Suite (M10 — Closing Silos #3 & #4).
//!
//! Wires live `cartridges/showcase/FrontierWorld.Wrela` (now directly importing Phase 40 §3.8
//! `std/planet.Wrela` + `std/sky.Wrela` astronomical solar/eclipse forcing and §3.6
//! `std/library_3d.Wrela` + `std/knowledge.Wrela` physical `WaveScroll`/`ShelfBrick` artifacts)
//! together with:
//!   - `wrela-flash::chunk_pager` (6-mineral paged crust, extraction, hydration, S6 cold slabs),
//!   - `wrela-flash::gutenberg_pack` (physical `WaveScroll`/`ShelfBrick` + `WaveCanvasSlab` cold bank,
//!     bounded-RAM `LibraryPager`, E4 Zone 15 isolation), and
//!   - `wrela-flash::experiment_ledger` (E1–E9 sealed `ExperimentManifest`, `BlindedFixtureRegistry`,
//!     `ResourceCostLedger`, `DurableAuditCheckpoint`)
//! across a full simulated power-loss cold-restore cycle on disk with bit-exact state, crust,
//! artifact, and ledger recovery + adversarial corruption and custody-violation negative controls.
use std::path::{Path, PathBuf};
use wrela_flash::chunk_pager::{
    ChunkCoord, ChunkPager, ChunkPagerError, CrustChunk, Mineral, morton3d_decode,
};
use wrela_flash::experiment_ledger::{
    BlindedFixtureRegistry, CustodyPartition, DurableAuditCheckpoint, E5_CONSECUTIVE_TRIGGER,
    ExperimentManifest, LedgerError, ResourceCostLedger,
};
use wrela_flash::gutenberg_pack::{
    CopyrightLicense, GutenbergCatalog, GutenbergError, LibraryAccessPolicy, LibraryPager,
    SEALED_EVAL_ZONE, ShelfAddress, SourceVolume, WaveCanvasKind, WaveCanvasSlab,
    content_hash_to_glyph8d, pack_library_to_cold_bank,
};
use wrela_flash::{FLASH_SLAB_MIN_BYTES, NvmeSlabStore};
use wrela_host::{WrelaHost, WrelaInstance};
use wrela_tune::{
    oracle::{Operation, OracleClient, OracleWorker},
    world::World,
};

const FRONTIER_WORLD: &str = include_str!("../../../cartridges/showcase/FrontierWorld.Wrela");

struct TempDirGuard(PathBuf);

impl TempDirGuard {
    fn new(tag: &str) -> Self {
        let dir = std::env::temp_dir().join(format!(
            "wrela_phase43_integrated_{tag}_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        Self(dir)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn fnv1a64(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h
}

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn worker() -> OracleWorker {
    let bin = root().join("spec/.lake/build/bin/wrela-oracle");
    OracleClient::discover(Some(&bin))
        .unwrap()
        .spawn_worker()
        .unwrap()
}

fn instantiate_frontier(w: &mut OracleWorker, src: &str) -> WrelaInstance {
    let path = root().join("cartridges/showcase/FrontierWorld.Wrela");
    let linked = w.link_file(&path, src.as_bytes()).unwrap();
    assert!(linked.accepted, "{}", linked.metadata);
    let wasm = w.request(Operation::Inspect, &linked.artifact, "wasm").unwrap();
    assert!(wasm.accepted, "{}", wasm.metadata);
    let initial = World::load_checked(w, &linked.artifact).unwrap();
    let init_bytes = initial.state().to_vec();
    let mut vm = WrelaHost::with_layout(initial.manifest.layout().into())
        .unwrap()
        .instantiate_cartridge(&wasm.artifact, &wasm.metadata, initial.manifest)
        .unwrap();
    vm.state_mut().copy_from_slice(&init_bytes);
    vm
}

fn assert_frontier_conservation(vm: &WrelaInstance) {
    let mut body_sum = 0i64;
    for a in 0..4 {
        let ch: i32 = vm.read_field("Body__charge", a).unwrap();
        let rs: i32 = vm.read_field("Body__reserve", a).unwrap();
        let ht: i32 = vm.read_field("Body__heat", a).unwrap();
        let ac: i32 = vm.read_field("Body__acoustic", a).unwrap();
        assert!(ch >= 0 && rs >= 0 && ht >= 0 && ac >= 0);
        assert_eq!(ch + rs + ht + ac, 240);
        body_sum += i64::from(ch + rs + ht + ac);
    }
    assert_eq!(body_sum, 960);

    let (mut water, mut carbon, mut matter, mut kiln_e) = (0i64, 0i64, 0i64, 0i64);
    for p in 0..4 {
        let sv: i32 = vm.read_field("sky_vapor", p).unwrap();
        let sw: i32 = vm.read_field("surface_water", p).unwrap();
        let sp: i32 = vm.read_field("soil_pore", p).unwrap();
        let ac: i32 = vm.read_field("air_carbon", p).unwrap();
        let pw: i32 = vm.read_field("plant_wood", p).unwrap();
        let kc: i32 = vm.read_field("kiln_clay", p).unwrap();
        let kr: i32 = vm.read_field("kiln_ceramic", p).unwrap();
        let kh: i32 = vm.read_field("kiln_heat", p).unwrap();
        let ce: i32 = vm.read_field("chem_energy", p).unwrap();
        assert!([sv, sw, sp, ac, pw, kc, kr, kh, ce].iter().all(|&v| v >= 0));
        water += i64::from(sv + sw + sp + pw + 2 * kc);
        carbon += i64::from(ac + pw);
        matter += i64::from(kc + kr);
        kiln_e += i64::from(kh + ce);
    }
    assert_eq!(water, 1632);
    assert_eq!(carbon, 400);
    assert_eq!(matter, 64);
    assert_eq!(kiln_e, 48000);
}

/// Sealed binary checkpoint for live `FrontierWorld` VM state + I/O buffers.
fn seal_frontier_checkpoint(tick: u32, vm: &WrelaInstance) -> Vec<u8> {
    let st = vm.state();
    let inp = vm.input();
    let out = vm.output();
    let mut buf = Vec::with_capacity(32 + st.len() + inp.len() + out.len());
    buf.extend_from_slice(b"WRELAFW1");
    buf.extend_from_slice(&tick.to_le_bytes());
    buf.extend_from_slice(&(st.len() as u32).to_le_bytes());
    buf.extend_from_slice(&(inp.len() as u32).to_le_bytes());
    buf.extend_from_slice(&(out.len() as u32).to_le_bytes());
    buf.extend_from_slice(st);
    buf.extend_from_slice(inp);
    buf.extend_from_slice(out);
    let csum = fnv1a64(&buf);
    buf.extend_from_slice(&csum.to_le_bytes());
    buf
}

fn restore_frontier_checkpoint(raw: &[u8], vm: &mut WrelaInstance) -> Result<u32, &'static str> {
    if raw.len() < 32 {
        return Err("checkpoint too short");
    }
    let payload = &raw[..raw.len() - 8];
    let found = u64::from_le_bytes(raw[raw.len() - 8..].try_into().unwrap());
    if found != fnv1a64(payload) {
        return Err("checkpoint checksum mismatch");
    }
    if &payload[0..8] != b"WRELAFW1" {
        return Err("bad magic");
    }
    let tick = u32::from_le_bytes(payload[8..12].try_into().unwrap());
    let st_len = u32::from_le_bytes(payload[12..16].try_into().unwrap()) as usize;
    let in_len = u32::from_le_bytes(payload[16..20].try_into().unwrap()) as usize;
    let out_len = u32::from_le_bytes(payload[20..24].try_into().unwrap()) as usize;
    if 24 + st_len + in_len + out_len != payload.len() {
        return Err("length mismatch");
    }
    let st = &payload[24..24 + st_len];
    let inp = &payload[24 + st_len..24 + st_len + in_len];
    let out = &payload[24 + st_len + in_len..];
    if st.len() != vm.state().len() || inp.len() != vm.input().len() || out.len() != vm.output().len()
    {
        return Err("buffer width mismatch");
    }
    vm.state_mut().copy_from_slice(st);
    vm.input_mut().copy_from_slice(inp);
    vm.output_mut().copy_from_slice(out);
    Ok(tick)
}

#[test]
fn phase43_frontier_world_planet_astronomy_and_library3d_wiring() {
    let mut w = worker();

    // 1. Daylight forcing (rain=3, seed=43, sky_base=180, phase_off=0, lunar_eclipse=0)
    // 2. Planetary night forcing (phase_off=32 -> opposite hemisphere, astro_insolation == 0)
    // 3. Physical disk-overlap solar eclipse (phase_off=0, lunar_eclipse=1 -> totality == 0)
    let drive_day: i32 = 4 | (43 << 8) | (180 << 16);
    let drive_night: i32 = 4 | (43 << 8) | (180 << 16) | (32 << 24);
    let drive_eclipse: i32 = 4 | (43 << 8) | (180 << 16) | (1 << 30);

    let run_regime = |w: &mut OracleWorker, drive: i32, ticks: u32| -> (i32, i32, i32, i32, i32, i32, i32) {
        let mut vm = instantiate_frontier(w, FRONTIER_WORLD);
        for _ in 0..ticks {
            assert!(vm.push_channel("env_drive", &drive.to_le_bytes()).unwrap());
            vm.step_v2(100_000_000).unwrap();
            assert_frontier_conservation(&vm);
        }
        (
            vm.read_field("planet_gravity", 0).unwrap(),
            vm.read_field("planet_horizon_m", 0).unwrap(),
            vm.read_field("astro_insolation", 0).unwrap(),
            vm.read_field("plant_wood", 0).unwrap(),
            vm.read_field("patch_rad", 0).unwrap(),
            vm.read_field("kiln_ceramic", 0).unwrap(),
            vm.read_field("shelf_addr", 0).unwrap(),
        )
    };

    let (g_day, hor_day, ins_day, wood_day, rad_day, cer_day, addr_day) =
        run_regime(&mut w, drive_day, 36);
    let (g_night, hor_night, ins_night, wood_night, rad_night, _cer_night, _addr_night) =
        run_regime(&mut w, drive_night, 36);
    // Physical disk-overlap solar eclipse:
    //   - During orbital conjunction (ticks 1..8, s_phase == 0), Moon aligns with Sun -> totality (insol == 0)!
    //   - By tick 36 (s_phase == 4, Moon at phase 2), Moon orbits clear -> insolation recovers to 256!
    let (_g_day8, _h_day8, ins_day8, wood_day8, rad_day8, _, _) =
        run_regime(&mut w, drive_day, 8);
    let (g_ecl8, hor_ecl8, ins_ecl8, wood_ecl8, rad_ecl8, _, _) =
        run_regime(&mut w, drive_eclipse, 8);
    let (_g_ecl36, _h_ecl36, ins_ecl36, wood_ecl36, _, _, _) =
        run_regime(&mut w, drive_eclipse, 36);

    // Phase 40 §3.8 Planet gravity & geometric horizon verified live inside FrontierWorld:
    assert!((9800..=9820).contains(&g_day), "expected Earth gravity mm/s^2, got {g_day}");
    assert_eq!(g_day, g_night);
    assert_eq!(g_day, g_ecl8);
    assert_eq!(hor_day, 4585, "expected 1.65 m eye unrefracted horizon 4585 m");
    assert_eq!(hor_night, 4585);
    assert_eq!(hor_ecl8, 4585);

    // Astronomical insolation causally drives botany & DeltaFlux radiance:
    assert_eq!(ins_day, 256, "daylight patch 0 must receive full insolation");
    assert_eq!(ins_day8, 256);
    assert_eq!(ins_night, 0, "planetary night (phase_off=32) must drop insolation to 0");
    assert_eq!(ins_ecl8, 0, "disk-overlap solar eclipse at conjunction (t=8) must hit totality (0)");
    assert_eq!(ins_ecl36, 256, "after Moon orbits out of conjunction (t=36), insolation must recover to 256");
    assert!(wood_day > 4, "daylight must drive botany growth ({wood_day})");
    assert_eq!(wood_night, 4, "planetary night must halt photosynthesis");
    assert!(wood_day8 > wood_ecl8, "conjunction totality must suppress botany vs daylight ({wood_day8} vs {wood_ecl8})");
    assert!(wood_ecl36 < wood_day, "early eclipse totality must leave cumulative wood deficit ({wood_ecl36} < {wood_day})");
    assert!(cer_day > 0, "daylight rain chain must still sinter ceramic ({cer_day})");
    assert_ne!(rad_day, rad_night, "DeltaFlux radiance must respond to planetary night");
    assert_ne!(rad_day8, rad_ecl8, "DeltaFlux radiance must respond to conjunction solar eclipse");

    // Phase 40 §3.6 Library3D ShelfBrick address (Patch 0 -> Zone 0, Aisle 0, Shelf 0, Slot 0):
    assert_eq!(addr_day, 0, "Patch 0 shelf_addr must map to open Zone 0 slot 0");
}

#[test]
fn phase43_integrated_cold_restore_frontier_crust_gutenberg_and_ledger() {
    let dir = TempDirGuard::new("cold_restore");
    let frontier_ckpt_path = dir.path().join("frontier_world.wckpt");
    let crust_slab_path = dir.path().join("crust_0_0_0.wslab");
    let crust_cert_path = dir.path().join("crust_0_0_0.cert");
    let library_slab_dir = dir.path().join("library_slabs");
    let library_catalog_path = dir.path().join("library.wcat");
    let canvas_slab_path = dir.path().join("workshop_canvas.wcvs");
    let ledger_ckpt_path = dir.path().join("experiment_audit.wled");

    let mut w = worker();
    let drive_day: i32 = 4 | (43 << 8) | (180 << 16);

    // =========================================================================
    // Phase 1: Live execution of FrontierWorld + ChunkPager + GutenbergPack +
    //          ExperimentLedger, then full atomic persistence to disk.
    // =========================================================================
    let mut vm_live = instantiate_frontier(&mut w, FRONTIER_WORLD);
    let mut vm_twin = instantiate_frontier(&mut w, FRONTIER_WORLD);
    for _ in 0..36 {
        assert!(vm_live.push_channel("env_drive", &drive_day.to_le_bytes()).unwrap());
        assert!(vm_twin.push_channel("env_drive", &drive_day.to_le_bytes()).unwrap());
        vm_live.step_v2(100_000_000).unwrap();
        vm_twin.step_v2(100_000_000).unwrap();
        assert_frontier_conservation(&vm_live);
    }
    assert_eq!(vm_live.state(), vm_twin.state());

    let live_water_p0: i32 = vm_live.read_field("surface_water", 0).unwrap();
    let live_wood_p0: i32 = vm_live.read_field("plant_wood", 0).unwrap();
    let live_ceramic_p0: i32 = vm_live.read_field("kiln_ceramic", 0).unwrap();
    let live_gravity_p0: i32 = vm_live.read_field("planet_gravity", 0).unwrap();
    assert!(live_wood_p0 > 4 && live_ceramic_p0 > 0);

    // Persist FrontierWorld checkpoint to disk.
    let fw_ckpt = seal_frontier_checkpoint(36, &vm_live);
    let fw_state_digest = fnv1a64(vm_live.state());
    std::fs::write(&frontier_ckpt_path, &fw_ckpt).unwrap();

    // Wire live FrontierWorld state into `wrela-flash::chunk_pager` (6-mineral crust):
    let crust_coord = ChunkCoord::new(0, 0, 0, 0);
    let (crust_digest_before, crust_summary_before, mined_mineral) = {
        let mut pager = ChunkPager::new(43u64, 64);
        pager.current_tick = 36;
        let chunk = pager.ensure_resident(crust_coord).unwrap();
        // Find a real non-bedrock solid mineral voxel in the generated 6-mineral column and extract it.
        let mut target = None;
        for m in 0..4096u16 {
            let v = chunk.get_morton(m);
            if v.mineral.is_solid() && v.mineral != Mineral::Bedrock {
                let (lx, ly, lz) = morton3d_decode(m);
                target = Some((lx, ly, lz, v.mineral));
                break;
            }
        }
        let (mx, my, mz, mine_min) =
            target.expect("6-mineral crust must contain extractable solid voxel");
        let mine_out = chunk.mine_voxel(mx, my, mz, 36).unwrap();
        assert_eq!(mine_out.mined_mineral, mine_min);
        assert!(!chunk.fragments.is_empty(), "mined voxel must conserve mass into fragment pool");
        // Couple live FrontierWorld water & biomass quanta into the crust chunk at voxel (0,15,0):
        chunk
            .add_water(0, 15, 0, u16::try_from(live_water_p0.max(1)).unwrap(), 36)
            .unwrap();
        chunk
            .add_biomass(0, 15, 0, u16::try_from(live_wood_p0.max(1)).unwrap(), 36)
            .unwrap();
        let _sup = chunk.run_support_passes(16, 36);
        // Schedule next active deep event far enough out so S6 sleep certification succeeds cleanly.
        chunk.next_active_tick = 100;
        let summary = chunk.restrict();
        assert!(summary.fragment_mass > 0 && summary.water_mass > 0 && summary.biomass > 0);
        let digest = chunk.canonical_digest();

        // Certify & evict to cold slab, then persist raw cold slab + SleepCert to disk!
        let cert = pager.sleep_chunk(crust_coord).unwrap();
        assert!(pager.is_sleeping(crust_coord) && !pager.is_resident(crust_coord));
        let entry = &pager.cold_bank[&crust_coord];
        std::fs::write(&crust_slab_path, &entry.slab).unwrap();
        let mut cert_bytes = Vec::with_capacity(24);
        cert_bytes.extend_from_slice(&cert.sleep_start_tick.to_le_bytes());
        cert_bytes.extend_from_slice(&cert.certified_until_tick.to_le_bytes());
        cert_bytes.extend_from_slice(&cert.state_digest.to_le_bytes());
        std::fs::write(&crust_cert_path, &cert_bytes).unwrap();
        (digest, summary, mine_min)
    };

    // Wire live FrontierWorld record into `wrela-flash::gutenberg_pack` (physical WaveScroll / ShelfBrick):
    let scroll_page_text = format!(
        "frontierfold tick36 wood{live_wood_p0} ceramic{live_ceramic_p0} gravity{live_gravity_p0} mineral{mined_mineral:?}"
    );
    let volumes = vec![
        SourceVolume {
            volume_id: 0,
            title: "FrontierWorld Workshop WaveScroll Patch 0".into(),
            license: CopyrightLicense::PublicDomainGutenberg,
            address: ShelfAddress {
                zone: 0,
                aisle: 0,
                shelf: 0,
                slot: 0,
            },
            representative_full_work: true,
            pages: vec![
                scroll_page_text.clone(),
                "euclid elements book1 prop47 kiln ceramic sintering ledger".into(),
            ],
        },
        SourceVolume {
            volume_id: 1,
            title: "Agricola De Re Metallica Excerpt".into(),
            license: CopyrightLicense::PublicDomainGutenberg,
            address: ShelfAddress {
                zone: 0,
                aisle: 0,
                shelf: 0,
                slot: 1,
            },
            representative_full_work: false,
            pages: vec![
                "agricola smelting clay silica water vapour heat conservation".into(),
            ],
        },
        SourceVolume {
            volume_id: 9600,
            title: "Sealed Zone 15 Evaluation Treatise".into(),
            license: CopyrightLicense::PublicDomainGutenberg,
            address: ShelfAddress {
                zone: SEALED_EVAL_ZONE,
                aisle: 0,
                shelf: 0,
                slot: 0,
            },
            representative_full_work: false,
            pages: vec![
                "sealedeval heldout confirmation tokenalpha tokenbeta tokengamma".into(),
            ],
        },
    ];
    let (catalog_glyph_0, catalog_hash_0) = {
        let mut store = NvmeSlabStore::open(&library_slab_dir).unwrap();
        let catalog = pack_library_to_cold_bank(&volumes, &mut store, FLASH_SLAB_MIN_BYTES).unwrap();
        assert_eq!(catalog.e4_receipt.intersecting_windows, 0);
        let entry0 = catalog.find(0).unwrap();
        assert_eq!(
            entry0.glyph_word,
            content_hash_to_glyph8d(entry0.content_hash),
            "ShelfBrick glyph word must derive deterministically from content hash"
        );
        catalog.persist_atomic(&library_catalog_path).unwrap();
        (entry0.glyph_word, entry0.content_hash)
    };

    // Also persist a physical 2D WaveCanvasSlab snapshot of the workshop kiln/grove state:
    let mut pixels = vec![0i32; 64];
    for i in 0..64usize {
        pixels[i] = ((i as i32 * 3 + live_wood_p0 + live_ceramic_p0) & 255).max(1);
    }
    let canvas_before = WaveCanvasSlab::fit_from_pixels(
        1,
        WaveCanvasKind::DrawableSlate,
        CopyrightLicense::PublicDomainGutenberg,
        None,
        8,
        &pixels,
        16,
    )
    .unwrap();
    let canvas_decoded_before = canvas_before.decode_pixels();
    std::fs::write(&canvas_slab_path, canvas_before.to_bytes()).unwrap();

    // Wire `wrela-flash::experiment_ledger` (E1–E9 manifest, custody registry, resource ledger):
    let mut custody_registry = BlindedFixtureRegistry::default();
    custody_registry
        .register_seed(43, CustodyPartition::DevelopmentPilot)
        .unwrap();
    custody_registry
        .seal_confirmation_fixture("phase43_heldout_900043", 900_043)
        .unwrap();
    assert!(matches!(
        custody_registry.authorize_seed_use(900_043, CustodyPartition::DevelopmentPilot),
        Err(LedgerError::SealedPartitionViolation { seed: 900_043 })
    ));

    let (manifest_commit_before, audit_bytes_before) = {
        let manifest = ExperimentManifest {
            manifest_id: "phase43-integrated-m10-001".into(),
            claim: "FrontierWorld + ChunkPager + GutenbergPack + ExperimentLedger cold-restore parity".into(),
            phase: "Phase43-M10".into(),
            arm: "integrated_world".into(),
            prior_tag: "b73ae77".into(),
            source_commit_digest: fw_state_digest,
            config_digest: crust_digest_before ^ catalog_hash_0,
            world_family: "FrontierWorld.Wrela".into(),
            lineage_ids: vec![43, 1001],
            intervention_tick: 36,
            partition: CustodyPartition::DevelopmentPilot,
            scorer_version: 1,
            hidden_task_digest: catalog_hash_0.max(1),
            primary_outcome: "cold_restore_bit_exact_and_conservation".into(),
            direction_higher_is_better: true,
            min_effect_delta_q16: 65_536,
            absolute_floor_q16: 65_536,
            outcome_range_q16: 65_536,
            budget_mj_per_arm: 500_000,
            budget_usd_cents: 500,
            timeout_horizon_ticks: 120,
            multiplicity_m: 3,
            alarm_consecutive_limit: E5_CONSECUTIVE_TRIGGER,
        };
        let mut ckpt = DurableAuditCheckpoint::new(manifest).unwrap();
        let mut rledger = ResourceCostLedger::default();
        rledger
            .charge_arm(true, 48_000, 1_200, 12, &ckpt.manifest)
            .unwrap();
        ckpt.costs = rledger;
        ckpt.verify_integrity().unwrap();
        let commit = ckpt.manifest.commitment_hash();
        let bytes = ckpt.to_bytes().unwrap();
        ckpt.persist_atomic(&ledger_ckpt_path).unwrap();
        (commit, bytes)
    };

    // Drop ALL live pre-power-loss FrontierWorld state (simulating total RAM wipe / hard power loss!).
    drop(vm_live);

    // =========================================================================
    // Phase 2: Cold-Restore strictly from disk files & verify bit-exact parity!
    // =========================================================================

    // 2A. Cold-restore FrontierWorld & verify 24 ticks of bit-exact continuation vs uninterrupted twin!
    let mut vm_restored = instantiate_frontier(&mut w, FRONTIER_WORLD);
    let restored_tick =
        restore_frontier_checkpoint(&std::fs::read(&frontier_ckpt_path).unwrap(), &mut vm_restored)
            .unwrap();
    assert_eq!(restored_tick, 36);
    assert_eq!(vm_restored.state(), vm_twin.state());
    assert_eq!(vm_restored.input(), vm_twin.input());
    assert_eq!(vm_restored.output(), vm_twin.output());
    for _ in 0..24 {
        assert!(vm_restored.push_channel("env_drive", &drive_day.to_le_bytes()).unwrap());
        assert!(vm_twin.push_channel("env_drive", &drive_day.to_le_bytes()).unwrap());
        vm_restored.step_v2(100_000_000).unwrap();
        vm_twin.step_v2(100_000_000).unwrap();
        assert_frontier_conservation(&vm_restored);
        assert_eq!(vm_restored.state(), vm_twin.state());
    }

    // 2B. Cold-restore 6-mineral ChunkPager slab from disk & verify exact digest/mass/energy!
    let raw_slab = std::fs::read(&crust_slab_path).unwrap();
    let raw_cert = std::fs::read(&crust_cert_path).unwrap();
    let expected_digest = u64::from_le_bytes(raw_cert[16..24].try_into().unwrap());
    let (reloaded_chunk, reloaded_cert) = CrustChunk::decode_cold_slab(&raw_slab).unwrap();
    assert_eq!(reloaded_cert.state_digest, expected_digest);
    assert_eq!(reloaded_chunk.canonical_digest(), crust_digest_before);
    assert_eq!(reloaded_chunk.restrict(), crust_summary_before);

    // 2C. Cold-restore GutenbergCatalog + LibraryPager + WaveCanvasSlab from disk!
    let reloaded_catalog = GutenbergCatalog::load(&library_catalog_path).unwrap();
    assert_eq!(reloaded_catalog.e4_receipt.intersecting_windows, 0);
    assert_eq!(reloaded_catalog.find(0).unwrap().glyph_word, catalog_glyph_0);
    assert_eq!(reloaded_catalog.find(0).unwrap().content_hash, catalog_hash_0);
    let reopened_store = NvmeSlabStore::open(&library_slab_dir).unwrap();
    let mut lib_pager = LibraryPager::new(
        reloaded_catalog,
        LibraryAccessPolicy {
            allow_sealed_zone15: false,
            max_open_volumes: 4,
            ram_cap_bytes: 128 * 1024,
        },
    )
    .unwrap();
    assert_eq!(
        lib_pager.read_page(0, 0, &reopened_store).unwrap(),
        scroll_page_text
    );
    assert!(lib_pager.resident_bytes() <= 128 * 1024);

    let canvas_reloaded =
        WaveCanvasSlab::from_bytes(&std::fs::read(&canvas_slab_path).unwrap()).unwrap();
    assert_eq!(canvas_reloaded.decode_pixels(), canvas_decoded_before);

    // 2D. Cold-restore DurableAuditCheckpoint from disk & verify exact integrity!
    let reloaded_ledger = DurableAuditCheckpoint::load(&ledger_ckpt_path).unwrap();
    reloaded_ledger.verify_integrity().unwrap();
    assert_eq!(reloaded_ledger.manifest.commitment_hash(), manifest_commit_before);
    assert_eq!(reloaded_ledger.to_bytes().unwrap(), audit_bytes_before);
    assert_eq!(reloaded_ledger.costs.treatment_mj, 48_000);
    assert_eq!(reloaded_ledger.costs.spend_usd_cents, 12);
}

#[test]
fn phase43_integrated_world_negative_corruption_and_custody_controls() {
    let dir = TempDirGuard::new("neg_controls");
    let library_slab_dir = dir.path().join("library_slabs");
    let library_catalog_path = dir.path().join("library.wcat");
    let ledger_ckpt_path = dir.path().join("experiment_audit.wled");

    let mut w = worker();
    let mut vm = instantiate_frontier(&mut w, FRONTIER_WORLD);
    vm.step_v2(100_000_000).unwrap();

    // 1. 1-bit tamper on persisted FrontierWorld checkpoint MUST fail closed!
    let mut bad_fw = seal_frontier_checkpoint(1, &vm);
    bad_fw[30] ^= 0x01;
    assert_eq!(
        restore_frontier_checkpoint(&bad_fw, &mut vm),
        Err("checkpoint checksum mismatch")
    );

    // 2. 1-bit tamper on persisted ChunkPager cold slab MUST fail closed!
    let mut pager = ChunkPager::new(99u64, 32);
    let coord = ChunkCoord::new(0, 0, 0, 0);
    pager.ensure_resident(coord).unwrap();
    let _cert = pager.sleep_chunk(coord).unwrap();
    let mut bad_slab = pager.cold_bank[&coord].slab.clone();
    bad_slab[16] ^= 0x80;
    assert!(matches!(
        CrustChunk::decode_cold_slab(&bad_slab),
        Err(ChunkPagerError::ChecksumMismatch { .. }) | Err(ChunkPagerError::CorruptSlab(_))
    ));

    // 3. 1-bit tamper on GutenbergCatalog AND unauthorized Zone 15 access MUST fail closed!
    let vols = vec![
        SourceVolume {
            volume_id: 10,
            title: "Open Volume 10".into(),
            license: CopyrightLicense::PublicDomainGutenberg,
            address: ShelfAddress {
                zone: 0,
                aisle: 0,
                shelf: 0,
                slot: 2,
            },
            representative_full_work: false,
            pages: vec!["open wing public archive text one two three four five six".into()],
        },
        SourceVolume {
            volume_id: 9601,
            title: "Sealed Zone 15 Fixture".into(),
            license: CopyrightLicense::PublicDomainGutenberg,
            address: ShelfAddress {
                zone: SEALED_EVAL_ZONE,
                aisle: 0,
                shelf: 0,
                slot: 1,
            },
            representative_full_work: false,
            pages: vec!["sealed zone fifteen isolated tokenx tokeny tokenz".into()],
        },
    ];
    let mut store = NvmeSlabStore::open(&library_slab_dir).unwrap();
    let catalog = pack_library_to_cold_bank(&vols, &mut store, FLASH_SLAB_MIN_BYTES).unwrap();
    catalog.persist_atomic(&library_catalog_path).unwrap();

    // Unauthorized Zone 15 read denied:
    let mut lib_pager = LibraryPager::new(
        catalog.clone(),
        LibraryAccessPolicy {
            allow_sealed_zone15: false,
            max_open_volumes: 4,
            ram_cap_bytes: 128 * 1024,
        },
    )
    .unwrap();
    assert!(matches!(
        lib_pager.read_page(9601, 0, &store),
        Err(GutenbergError::SealedZoneDenied {
            volume_id: 9601,
            zone: 15
        })
    ));

    // 1-bit flip in serialized GutenbergCatalog rejected:
    let mut bad_cat = catalog.to_bytes().unwrap();
    let flip_idx = bad_cat.len() / 2;
    bad_cat[flip_idx] ^= 0x01;
    assert!(GutenbergCatalog::from_bytes(&bad_cat).is_err());

    // 4. 1-bit tamper on DurableAuditCheckpoint AND E4 sealed seed reuse MUST fail closed!
    let manifest = ExperimentManifest {
        manifest_id: "phase43-neg-control".into(),
        claim: "Negative corruption and custody rejection".into(),
        phase: "Phase43-M10".into(),
        arm: "neg_control".into(),
        prior_tag: "b73ae77".into(),
        source_commit_digest: 0x1122_3344_5566_7788,
        config_digest: 0x99AA_BBCC_DDEE_FF00,
        world_family: "FrontierWorld.Wrela".into(),
        lineage_ids: vec![1],
        intervention_tick: 1,
        partition: CustodyPartition::DevelopmentPilot,
        scorer_version: 1,
        hidden_task_digest: 0xCAFE_BABE,
        primary_outcome: "rejection".into(),
        direction_higher_is_better: true,
        min_effect_delta_q16: 65_536,
        absolute_floor_q16: 65_536,
        outcome_range_q16: 65_536,
        budget_mj_per_arm: 100_000,
        budget_usd_cents: 100,
        timeout_horizon_ticks: 60,
        multiplicity_m: 1,
        alarm_consecutive_limit: E5_CONSECUTIVE_TRIGGER,
    };
    let audit = DurableAuditCheckpoint::new(manifest).unwrap();
    let mut reg = BlindedFixtureRegistry::default();
    reg.seal_confirmation_fixture("sealed_official_901", 901).unwrap();
    assert!(matches!(
        reg.authorize_seed_use(901, CustodyPartition::DevelopmentPilot),
        Err(LedgerError::SealedPartitionViolation { seed: 901 })
    ));
    audit.persist_atomic(&ledger_ckpt_path).unwrap();

    let mut bad_led = std::fs::read(&ledger_ckpt_path).unwrap();
    let led_flip = bad_led.len() / 2;
    bad_led[led_flip] ^= 0x04;
    assert!(DurableAuditCheckpoint::from_bytes(&bad_led).is_err());
}
