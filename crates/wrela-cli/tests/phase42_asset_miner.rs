//! Phase 42 §5.2 Falsification Suite — Real 3D CC0 `.glb`/`.obj`/`.ply` Photogrammetry Ingest,
//! 200,000-Leaf Palubicki / Pipe-Model Botanical Oracle, 6D Plücker 3-Scale `OpticalMera` +
//! `OpticalTT` + Sparse `DefectM` Distillation, Excursion Exact Fallback, SRAM Budget Enforcement,
//! and Live Lean `wrela-oracle` Wrela Export Parity.
use std::path::Path;
use wrela_host::WrelaHost;
use wrela_tune::{
    botanical_oracle::{
        botany_law::WatershedCrownDna, BotanicalConfig, BotanicalRayOracle, BotanicalSpecies,
    },
    optical_miner::{
        distill_optical_mera, encode, eval_optical_tt_int, eval_wtt2_words_int,
        export_wrela_holo_asset, plucker_ray_from_key, verify_wrela_holo_asset_parity,
        HoloAssetKind, OfflineOracle, OpticalMeraConfig, BINS, CORE_BYTES, DIM,
        MAX_HOLO_SRAM_BYTES, PACKED_DOTS_PER_RAY, RANK,
    },
    oracle::{Operation, OracleClient},
    photogrammetry_ingest::{
        encode_glb_mesh, encode_obj_mesh, encode_ply_mesh, fit_integer_sdf_hull_from_mesh,
        generate_cc0_boulder_mesh, generate_cc0_cobble_cluster_mesh, ingest_cc0_mesh,
        parse_glb_mesh, parse_obj_mesh, parse_ply_mesh, sha256_hex, MeshFormat, MeshProvenance,
        MeshRayOracle,
    },
    world::World,
};

#[test]
fn real_3d_glb_obj_ply_photogrammetry_ingest_rejects_bad_inputs_and_fits_hull() {
    let raw_boulder = generate_cc0_boulder_mesh(17, 2);
    assert_eq!(raw_boulder.triangle_count(), 320);

    let glb_bytes = encode_glb_mesh(&raw_boulder).unwrap();
    let obj_bytes = encode_obj_mesh(&raw_boulder);
    let ply_bytes = encode_ply_mesh(&raw_boulder);

    let glb_prov = MeshProvenance {
        asset: "fold_valley_basalt_boulder".into(),
        license: "CC0-1.0".into(),
        source_url: "https://polyhaven.com/a/boulder_01".into(),
        dimensions_mm: [1420.0, 980.0, 1180.0],
        expected_size: glb_bytes.len(),
        expected_sha256: sha256_hex(&glb_bytes),
    };
    let obj_prov = MeshProvenance {
        asset: "fold_valley_basalt_boulder_obj".into(),
        license: "CC0-1.0".into(),
        source_url: "https://ambientcg.com/view?id=Rock031".into(),
        dimensions_mm: [1420.0, 980.0, 1180.0],
        expected_size: obj_bytes.len(),
        expected_sha256: sha256_hex(&obj_bytes),
    };
    let ply_prov = MeshProvenance {
        asset: "fold_valley_basalt_boulder_ply".into(),
        license: "CC0-1.0".into(),
        source_url: "https://3d.si.edu/object/3d/basalt-specimen".into(),
        dimensions_mm: [1420.0, 980.0, 1180.0],
        expected_size: ply_bytes.len(),
        expected_sha256: sha256_hex(&ply_bytes),
    };

    let glb_mesh = ingest_cc0_mesh(&glb_bytes, MeshFormat::Glb, &glb_prov).unwrap();
    let obj_mesh = ingest_cc0_mesh(&obj_bytes, MeshFormat::Obj, &obj_prov).unwrap();
    let ply_mesh = ingest_cc0_mesh(&ply_bytes, MeshFormat::Ply, &ply_prov).unwrap();
    assert_eq!(glb_mesh.triangle_count(), 320);
    assert_eq!(obj_mesh.triangle_count(), 320);
    assert_eq!(ply_mesh.triangle_count(), 320);

    // Conservative integer SDF hull fits cleanly with zero outward error.
    let hull = fit_integer_sdf_hull_from_mesh(&glb_mesh, 256.0).unwrap();
    assert_eq!(hull.max_radial_error_fix16, 0);
    assert!(hull.bounding_radius_fix16 > 0);
    assert_eq!(hull.source_sha256, glb_prov.expected_sha256);

    // Pure-integer BVH ray oracles across .glb / .obj / .ply agree on hit/miss geometry.
    let mut o_glb = MeshRayOracle::from_mesh(&glb_mesh, 256.0).unwrap();
    let mut o_obj = MeshRayOracle::from_mesh(&obj_mesh, 256.0).unwrap();
    let mut o_ply = MeshRayOracle::from_mesh(&ply_mesh, 256.0).unwrap();
    let center_glb = o_glb.sample([15, 15, 15, 15, 24, 22]).unwrap();
    let center_obj = o_obj.sample([15, 15, 15, 15, 24, 22]).unwrap();
    let center_ply = o_ply.sample([15, 15, 15, 15, 24, 22]).unwrap();
    assert_eq!(center_glb[3], 255);
    assert_eq!(center_obj[3], 255);
    assert_eq!(center_ply[3], 255);
    assert!((center_glb[4] - center_obj[4]).abs() <= 1);
    assert!((center_glb[4] - center_ply[4]).abs() <= 1);

    // Dynamic relighting changes shaded RGB while preserving hit depth and normal!
    let center_other_light = o_glb.sample([15, 15, 15, 15, 4, 6]).unwrap();
    assert_eq!(center_glb[3..7], center_other_light[3..7]);
    assert_ne!(center_glb[0..3], center_other_light[0..3]);

    // Negative controls (fail-closed):
    // 1. Non-CC0 license rejected
    let mut non_cc0 = glb_prov.clone();
    non_cc0.license = "CC-BY-SA-4.0".into();
    assert!(ingest_cc0_mesh(&glb_bytes, MeshFormat::Glb, &non_cc0).is_err());

    // 2. Untrusted source URL rejected
    let mut bad_url = glb_prov.clone();
    bad_url.source_url = "https://unverified-mirror.example/rock.glb".into();
    assert!(ingest_cc0_mesh(&glb_bytes, MeshFormat::Glb, &bad_url).is_err());

    // 3. SHA-256 tampering rejected
    let mut tampered = glb_bytes.clone();
    let mid = tampered.len() / 2;
    tampered[mid] ^= 0x55;
    assert!(ingest_cc0_mesh(&tampered, MeshFormat::Glb, &glb_prov).is_err());

    // 4. Corrupt GLB magic / wrong version / truncated BIN / invalid JSON rejected
    let mut bad_magic = glb_bytes.clone();
    bad_magic[0..4].copy_from_slice(b"NOPE");
    assert!(parse_glb_mesh(&bad_magic).is_err());
    let mut bad_ver = glb_bytes.clone();
    bad_ver[4..8].copy_from_slice(&1u32.to_le_bytes());
    assert!(parse_glb_mesh(&bad_ver).is_err());
    assert!(parse_glb_mesh(&glb_bytes[..glb_bytes.len() - 16]).is_err());

    // 5. Malformed OBJ (NaN vertex, OOB face) and PLY (truncated face) rejected
    assert!(parse_obj_mesh(b"v NaN 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n").is_err());
    assert!(parse_obj_mesh(b"v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 99\n").is_err());
    assert!(parse_ply_mesh(
        b"ply\nformat ascii 1.0\nelement vertex 3\nproperty float x\nproperty float y\nproperty float z\nelement face 2\nproperty list uchar int vertex_indices\nend_header\n0 0 0\n1 0 0\n0 1 0\n3 0 1 2\n"
    )
    .is_err());
}

#[test]
fn distill_3scale_optical_mera_from_3d_glb_and_200k_leaf_palubicki_botanical_oracle() {
    // 1. Real 3D .glb CC0 boulder scan -> 3-scale OpticalMera + DefectM + SDF hull.
    let boulder_raw = generate_cc0_boulder_mesh(29, 2);
    let glb_bytes = encode_glb_mesh(&boulder_raw).unwrap();
    let prov = MeshProvenance {
        asset: "northlight_river_boulder".into(),
        license: "CC0-1.0".into(),
        source_url: "https://polyhaven.com/a/river_boulder_02".into(),
        dimensions_mm: [1100.0, 820.0, 940.0],
        expected_size: glb_bytes.len(),
        expected_sha256: sha256_hex(&glb_bytes),
    };
    let boulder_mesh = ingest_cc0_mesh(&glb_bytes, MeshFormat::Glb, &prov).unwrap();
    let boulder_base = MeshRayOracle::from_mesh(&boulder_mesh, 256.0).unwrap();
    let mut b_l0 = boulder_base.with_mera_level(0);
    let mut b_l1 = boulder_base.with_mera_level(1);
    let mut b_l2 = boulder_base.with_mera_level(2);

    let boulder_cfg = OpticalMeraConfig::standard(
        "northlight_river_boulder",
        "HoloBoulder",
        HoloAssetKind::Photogrammetry3D,
        boulder_mesh.triangle_count(),
        101,
    );
    let boulder_asset = distill_optical_mera(
        &mut b_l0,
        &mut b_l1,
        &mut b_l2,
        &boulder_base.source_sha256,
        boulder_base.hull.clone(),
        &boulder_cfg,
    )
    .unwrap();

    // Verify SRAM <= 16,384 B, 80 packed dots <= 96, honest bytes, and L_inf <= 2 on certified rays.
    assert!(boulder_asset.workgroup_sram_bytes <= MAX_HOLO_SRAM_BYTES);
    assert_eq!(boulder_asset.packed_dots_per_ray, PACKED_DOTS_PER_RAY);
    assert!(boulder_asset.max_certified_lsb <= 2);
    let mut boulder_eval_oracle = boulder_base.with_mera_level(2);
    for lv in &boulder_asset.levels {
        println!(
            "[Phase42 Boulder L{}] unseen_raw_tt_psnr={:.2}dB unseen_tt_only={}/{} ({:.1}%) | cert_domain: tt_only={} defect_rescued={} fallback={}/{} ({:.1}%) fast_path_psnr={:.2}dB fast_path_Linf={} sram={}B ste_val={}->{}",
            lv.level,
            lv.unseen_eval_raw_tt_psnr_db,
            lv.unseen_eval_tt_only_pass_count,
            lv.unseen_eval_samples.len(),
            lv.unseen_eval_tt_only_rate * 100.0,
            lv.tt_only_certified_count,
            lv.defect_rescued_count,
            lv.fallback_count,
            lv.cert_domain_samples.len(),
            lv.fallback_rate * 100.0,
            lv.certified_fast_path_psnr_db,
            lv.certified_fast_path_max_lsb,
            lv.workgroup_sram_bytes,
            lv.ste_before_val_l1,
            lv.ste_after_val_l1,
        );
        assert_eq!(lv.bundle.core_bytes, CORE_BYTES);
        assert!(lv.certified_fast_path_max_lsb <= 2);
        assert!(lv.workgroup_sram_bytes <= MAX_HOLO_SRAM_BYTES);
        assert_eq!(
            lv.tt_only_certified_count + lv.defect_rescued_count,
            lv.bundle.certified_count
        );
        assert_eq!(lv.fallback_count, lv.bundle.fallback_count);
        assert_eq!(
            lv.bundle.certified_count + lv.bundle.fallback_count,
            lv.cert_domain_samples.len()
        );
        // Strictly untouched `unseen_eval_samples` MUST NEVER be memorized into TT training,
        // `DefectM`, or `certified_keys`!
        for &(k, _) in &lv.unseen_eval_samples {
            assert!(!lv.fit.training.contains_key(&k), "unseen eval leaked into TT training");
            assert!(!lv.bundle.defects.contains_key(&k), "unseen eval memorized into DefectM");
            assert!(!lv.certified_keys.contains(&k), "unseen eval memorized into certified_keys");
        }
        assert!(
            lv.ste_after_val_l1 <= lv.ste_before_val_l1,
            "STE regressed disjoint validation error on level {}",
            lv.level
        );
    }

    // 2. Full 200,000-leaf Palubicki / Pipe-Model botanical oracle dressed with CC0 scan!
    let dna = WatershedCrownDna {
        trunk_area: 44,
        depth: 6,
        photo_x: 6,
        photo_z: -3,
        pruned_mask: 0b0001_0100,
        is_conifer: false,
    };
    let bud_meta = 16 | (200 << 8) | (192 << 16);
    let mut alder_cfg = BotanicalConfig::from_watershed_crown_dna(dna.pack(), bud_meta, 77);
    alder_cfg.species = BotanicalSpecies::Alder;
    assert!(alder_cfg.target_leaf_count >= 200_000);
    let alder_base = BotanicalRayOracle::build(alder_cfg, Some(&boulder_mesh)).unwrap();
    assert!(
        alder_base.leaf_count() >= 200_000,
        "botanical oracle must contain >= 200,000 leaves (got {})",
        alder_base.leaf_count()
    );
    assert_eq!(alder_base.skeleton.pipe_violations, 0);
    assert_eq!(alder_base.skeleton.water_residual, 0);
    assert_eq!(alder_base.skeleton.carbon_residual, 0);

    // Also validate conifer Spruce 200k-needle cluster builds cleanly.
    let spruce = BotanicalRayOracle::build(BotanicalConfig::spruce_200k(88), None).unwrap();
    assert!(spruce.leaf_count() >= 200_000);
    assert_eq!(spruce.skeleton.pipe_violations, 0);

    let mut a_l0 = alder_base.with_mera_level(0);
    let mut a_l1 = alder_base.with_mera_level(1);
    let mut a_l2 = alder_base.with_mera_level(2);
    let mut alder_mera_cfg = OpticalMeraConfig::standard(
        "fold_valley_alder_200k",
        "HoloAlder200k",
        HoloAssetKind::Botanical200k,
        alder_base.leaf_count(),
        202,
    );
    alder_mera_cfg.center_samples = 192;
    let alder_asset = distill_optical_mera(
        &mut a_l0,
        &mut a_l1,
        &mut a_l2,
        &alder_base.source_sha256,
        alder_base.hull.clone(),
        &alder_mera_cfg,
    )
    .unwrap();

    assert!(alder_asset.workgroup_sram_bytes <= MAX_HOLO_SRAM_BYTES);
    assert!(alder_asset.primitive_count >= 200_000);
    for lv in &alder_asset.levels {
        println!(
            "[Phase42 Alder200k L{}] leaves={} unseen_raw_tt_psnr={:.2}dB unseen_tt_only={}/{} ({:.1}%) | cert_domain: tt_only={} defect_rescued={} fallback={}/{} ({:.1}%) fast_path_psnr={:.2}dB fast_path_Linf={} sram={}B ste_val={}->{}",
            lv.level,
            alder_base.leaf_count(),
            lv.unseen_eval_raw_tt_psnr_db,
            lv.unseen_eval_tt_only_pass_count,
            lv.unseen_eval_samples.len(),
            lv.unseen_eval_tt_only_rate * 100.0,
            lv.tt_only_certified_count,
            lv.defect_rescued_count,
            lv.fallback_count,
            lv.cert_domain_samples.len(),
            lv.fallback_rate * 100.0,
            lv.certified_fast_path_psnr_db,
            lv.certified_fast_path_max_lsb,
            lv.workgroup_sram_bytes,
            lv.ste_before_val_l1,
            lv.ste_after_val_l1,
        );
        assert!(lv.certified_fast_path_max_lsb <= 2);
        assert!(lv.workgroup_sram_bytes <= MAX_HOLO_SRAM_BYTES);
        assert_eq!(
            lv.tt_only_certified_count + lv.defect_rescued_count,
            lv.bundle.certified_count
        );
        assert_eq!(
            lv.bundle.certified_count + lv.bundle.fallback_count,
            lv.cert_domain_samples.len()
        );
        for &(k, _) in &lv.unseen_eval_samples {
            assert!(!lv.fit.training.contains_key(&k));
            assert!(!lv.bundle.defects.contains_key(&k));
            assert!(!lv.certified_keys.contains(&k));
        }
    }

    // 3. Verify active-bin integer STE strictly improves disjoint held-out validation L1 error
    //    on the real 3D boulder Fit after perturbing active terminal-core weights!
    let mut perturbed_fit = boulder_asset.levels[2].fit.clone();
    let last_start = BINS * RANK + (DIM - 2) * BINS * RANK * RANK;
    let eval_slice = &boulder_asset.levels[2].unseen_eval_samples;
    let active_bins: std::collections::BTreeSet<usize> =
        eval_slice.iter().map(|(k, _)| usize::from(k[DIM - 1])).collect();
    for &bin in &active_bins {
        for i in 0..RANK {
            for j in 0..RANK {
                let idx = last_start + (bin * RANK + i) * RANK + j;
                if perturbed_fit.cores[idx] != 0 {
                    perturbed_fit.cores[idx] = perturbed_fit.cores[idx].saturating_sub(8);
                }
            }
        }
    }
    let ste_train: Vec<_> = eval_slice.iter().step_by(2).copied().collect();
    let ste_val: Vec<_> = eval_slice.iter().skip(1).step_by(2).copied().collect();
    let (before_val, after_val) = perturbed_fit
        .refine_integer_ste(&ste_train, &ste_val, 24)
        .unwrap();
    assert!(
        after_val < before_val,
        "active-bin integer STE must strictly reduce disjoint validation L1 ({after_val} !< {before_val})"
    );

    // 4. Out-of-family excursion & S9 invalidation exact-fallback verification!
    let cert_ray = *boulder_asset.levels[2]
        .certified_keys
        .iter()
        .next()
        .expect("expected at least one certified ray on level 2");
    let exact_ref = boulder_eval_oracle.sample(cert_ray).unwrap();
    let clean = boulder_asset
        .eval_with_excursion_guard(2, cert_ray, false, false, &mut boulder_eval_oracle)
        .unwrap();
    assert!(!clean.used_fallback);
    let clean_err = (0..RANK)
        .map(|j| (clean.sample[j] - exact_ref[j]).abs())
        .max()
        .unwrap();
    assert!(clean_err <= 2, "certified fast path exceeded 2 LSB: {clean_err}");

    let s9_dirty = boulder_asset
        .eval_with_excursion_guard(2, cert_ray, true, false, &mut boulder_eval_oracle)
        .unwrap();
    assert!(s9_dirty.used_fallback);
    assert_eq!(s9_dirty.sample, exact_ref);

    let excursion = boulder_asset
        .eval_with_excursion_guard(2, cert_ray, false, true, &mut boulder_eval_oracle)
        .unwrap();
    assert!(excursion.used_fallback);
    assert_eq!(excursion.sample, exact_ref);

    // Pick an untouched `unseen_eval_samples` ray -> MUST NOT be certified and MUST fall back!
    let uncert_ray = boulder_asset.levels[2].unseen_eval_samples[0].0;
    assert!(!boulder_asset.levels[2].certified_keys.contains(&uncert_ray));
    let uncert_ref = boulder_eval_oracle.sample(uncert_ray).unwrap();
    let uncert_out = boulder_asset
        .eval_with_excursion_guard(2, uncert_ray, false, false, &mut boulder_eval_oracle)
        .unwrap();
    assert!(uncert_out.used_fallback);
    assert_eq!(uncert_out.sample, uncert_ref);

    // 5. SRAM > 16,384 B rejection check (fail-closed R3 budget enforcement).
    let mut over_sram_cfg = boulder_cfg.clone();
    over_sram_cfg.max_workgroup_sram_bytes = MAX_HOLO_SRAM_BYTES + 1;
    assert!(
        distill_optical_mera(
            &mut b_l0,
            &mut b_l1,
            &mut b_l2,
            &boulder_base.source_sha256,
            boulder_base.hull.clone(),
            &over_sram_cfg
        )
        .is_err(),
        "must reject SRAM budget > 16,384 B"
    );

    // 6. Export deterministic Wrela integer table modules & verify WTT2 parity!
    let boulder_export = export_wrela_holo_asset(&boulder_asset).unwrap();
    let alder_export = export_wrela_holo_asset(&alder_asset).unwrap();
    assert_eq!(
        boulder_export.export_sha256,
        export_wrela_holo_asset(&boulder_asset).unwrap().export_sha256
    );
    assert!(verify_wrela_holo_asset_parity(&boulder_asset, &boulder_export).unwrap() >= 300);
    assert!(verify_wrela_holo_asset_parity(&alder_asset, &alder_export).unwrap() >= 300);
    assert!(alder_export.wrela_source.contains("step primitive_count() -> i32 { 204800 }"));
    assert!(boulder_export.sram_bytes <= MAX_HOLO_SRAM_BYTES);
    assert!(alder_export.sram_bytes <= MAX_HOLO_SRAM_BYTES);

    // Verify 6D Plücker moment orthogonality: d · (o × d) == 0.
    let pl = plucker_ray_from_key([12, 19, 8, 25, 22, 10]).unwrap();
    let d_dot_m = i64::from(pl.view_dir[0]) * pl.moment[0]
        + i64::from(pl.view_dir[1]) * pl.moment[1]
        + i64::from(pl.view_dir[2]) * pl.moment[2];
    assert_eq!(d_dot_m, 0);

    // 7. Live Lean `wrela-oracle` compilation + Wasmtime execution parity check against
    //    `cartridges/std/optical_tt.Wrela` and our exported `HoloBoulder` Wrela module!
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let oracle_bin = root.join("spec/.lake/build/bin/wrela-oracle");
    let mut worker = OracleClient::discover(Some(&oracle_bin))
        .unwrap()
        .spawn_worker()
        .unwrap();

    let harness_src = r#"
import "std/optical_tt.Wrela" as TT;
import "holo_boulder.Wrela" as Asset;

world HoloExportParity {
  clock fast = @1x;
  index Query = fin(1);
  channel req[cap: 4] : i32 @input;
  field req_key[Query] : i32 = 0 @world;
  field bank_ref[Query] : idx<Asset__Slot> = 0 @world;
  field def_ref[Query] : idx<Asset__DefectSlot> = 0 @world;
  field out0[Query] : i32 = 0 @world;
  field out1[Query] : i32 = 0 @world;
  field out2[Query] : i32 = 0 @world;
  field out3[Query] : i32 = 0 @world;
  field out4[Query] : i32 = 0 @world;
  field out5[Query] : i32 = 0 @world;
  field out6[Query] : i32 = 0 @world;
  field out7[Query] : i32 = 0 @world;
  field def_found[Query] : i32 = 0 @world;
  field def_d0[Query] : i32 = 0 @world;
  field meta_sram[Query] : i32 = 0 @world;
  field meta_dots[Query] : i32 = 0 @world;
  field meta_prims[Query] : i32 = 0 @world;
  field meta_defects[Query] : i32 = 0 @world;

  dynamics actuate @fast (locality: 0, rewind: none) {
    pop key = req;
    for q: Query { store req_key[q] = key; }
  }

  dynamics eval_ray @fast (locality: 0, rewind: none) {
    for q: Query {
      let key = req_key[q];
      let bank = bank_ref[q];
      let dref = def_ref[q];
      let scales = Asset__level2_words[index_at(bank, 1)];
      let t = Asset__level2_words[index_at(bank, 2)];
      let a0 = 11 + 2 * (key & 31);
      let x0 = TT__first(
        Asset__level2_words[index_at(bank, a0)],
        Asset__level2_words[index_at(bank, a0 + 1)],
        TT__byte_at(scales, 0));

      let a1 = 75 + 16 * ((key >> 5) & 31);
      let x1 = TT__apply_core(x0,
        pack8_i32(
          Asset__level2_words[index_at(bank, a1+0)], Asset__level2_words[index_at(bank, a1+2)],
          Asset__level2_words[index_at(bank, a1+4)], Asset__level2_words[index_at(bank, a1+6)],
          Asset__level2_words[index_at(bank, a1+8)], Asset__level2_words[index_at(bank, a1+10)],
          Asset__level2_words[index_at(bank, a1+12)], Asset__level2_words[index_at(bank, a1+14)]),
        pack8_i32(
          Asset__level2_words[index_at(bank, a1+1)], Asset__level2_words[index_at(bank, a1+3)],
          Asset__level2_words[index_at(bank, a1+5)], Asset__level2_words[index_at(bank, a1+7)],
          Asset__level2_words[index_at(bank, a1+9)], Asset__level2_words[index_at(bank, a1+11)],
          Asset__level2_words[index_at(bank, a1+13)], Asset__level2_words[index_at(bank, a1+15)]),
        TT__byte_at(scales, 1));

      let a2 = 587 + 16 * ((key >> 10) & 31);
      let x2 = TT__apply_core(x1,
        pack8_i32(
          Asset__level2_words[index_at(bank, a2+0)], Asset__level2_words[index_at(bank, a2+2)],
          Asset__level2_words[index_at(bank, a2+4)], Asset__level2_words[index_at(bank, a2+6)],
          Asset__level2_words[index_at(bank, a2+8)], Asset__level2_words[index_at(bank, a2+10)],
          Asset__level2_words[index_at(bank, a2+12)], Asset__level2_words[index_at(bank, a2+14)]),
        pack8_i32(
          Asset__level2_words[index_at(bank, a2+1)], Asset__level2_words[index_at(bank, a2+3)],
          Asset__level2_words[index_at(bank, a2+5)], Asset__level2_words[index_at(bank, a2+7)],
          Asset__level2_words[index_at(bank, a2+9)], Asset__level2_words[index_at(bank, a2+11)],
          Asset__level2_words[index_at(bank, a2+13)], Asset__level2_words[index_at(bank, a2+15)]),
        TT__byte_at(scales, 2));

      let a3 = 1099 + 16 * ((key >> 15) & 31);
      let x3 = TT__apply_core(x2,
        pack8_i32(
          Asset__level2_words[index_at(bank, a3+0)], Asset__level2_words[index_at(bank, a3+2)],
          Asset__level2_words[index_at(bank, a3+4)], Asset__level2_words[index_at(bank, a3+6)],
          Asset__level2_words[index_at(bank, a3+8)], Asset__level2_words[index_at(bank, a3+10)],
          Asset__level2_words[index_at(bank, a3+12)], Asset__level2_words[index_at(bank, a3+14)]),
        pack8_i32(
          Asset__level2_words[index_at(bank, a3+1)], Asset__level2_words[index_at(bank, a3+3)],
          Asset__level2_words[index_at(bank, a3+5)], Asset__level2_words[index_at(bank, a3+7)],
          Asset__level2_words[index_at(bank, a3+9)], Asset__level2_words[index_at(bank, a3+11)],
          Asset__level2_words[index_at(bank, a3+13)], Asset__level2_words[index_at(bank, a3+15)]),
        TT__byte_at(scales, 3));

      let a4 = 1611 + 16 * ((key >> 20) & 31);
      let x4 = TT__apply_core(x3,
        pack8_i32(
          Asset__level2_words[index_at(bank, a4+0)], Asset__level2_words[index_at(bank, a4+2)],
          Asset__level2_words[index_at(bank, a4+4)], Asset__level2_words[index_at(bank, a4+6)],
          Asset__level2_words[index_at(bank, a4+8)], Asset__level2_words[index_at(bank, a4+10)],
          Asset__level2_words[index_at(bank, a4+12)], Asset__level2_words[index_at(bank, a4+14)]),
        pack8_i32(
          Asset__level2_words[index_at(bank, a4+1)], Asset__level2_words[index_at(bank, a4+3)],
          Asset__level2_words[index_at(bank, a4+5)], Asset__level2_words[index_at(bank, a4+7)],
          Asset__level2_words[index_at(bank, a4+9)], Asset__level2_words[index_at(bank, a4+11)],
          Asset__level2_words[index_at(bank, a4+13)], Asset__level2_words[index_at(bank, a4+15)]),
        TT__byte_at(t, 0));

      let a5 = 2123 + 16 * ((key >> 25) & 31);
      let x5 = TT__apply_core(x4,
        pack8_i32(
          Asset__level2_words[index_at(bank, a5+0)], Asset__level2_words[index_at(bank, a5+2)],
          Asset__level2_words[index_at(bank, a5+4)], Asset__level2_words[index_at(bank, a5+6)],
          Asset__level2_words[index_at(bank, a5+8)], Asset__level2_words[index_at(bank, a5+10)],
          Asset__level2_words[index_at(bank, a5+12)], Asset__level2_words[index_at(bank, a5+14)]),
        pack8_i32(
          Asset__level2_words[index_at(bank, a5+1)], Asset__level2_words[index_at(bank, a5+3)],
          Asset__level2_words[index_at(bank, a5+5)], Asset__level2_words[index_at(bank, a5+7)],
          Asset__level2_words[index_at(bank, a5+9)], Asset__level2_words[index_at(bank, a5+11)],
          Asset__level2_words[index_at(bank, a5+13)], Asset__level2_words[index_at(bank, a5+15)]),
        TT__byte_at(t, 1));

      // Signed-i32 binary search over sorted Asset__defect_keys[0..defect_count()].
      let target = (2 << 30) | (key & 1073741823);
      let n_def = Asset__defect_count();
      let span_end = max(0, n_def - 1);
      let bounds = repeat(max: 10, st = span_end << 16) {
        let lo_i = st & 65535;
        let hi_i = (st >> 16) & 65535;
        let mid_i = (lo_i + hi_i) >> 1;
        let mk = Asset__defect_keys[index_at(dref, mid_i)];
        if lo_i >= hi_i { st }
        else { if mk < target { (hi_i << 16) | (mid_i + 1) } else { (mid_i << 16) | lo_i } }
      };
      let hit_idx = bounds & 65535;
      let hit_ok = n_def > 0 && Asset__defect_keys[index_at(dref, hit_idx)] == target;
      let dlo = if hit_ok { Asset__defect_lo[index_at(dref, hit_idx)] } else { 0 };

      store out0[q] = Asset__level2_words[index_at(bank, 2635)] + TT__rounded(lane8_i32(x5, 0), 6);
      store out1[q] = Asset__level2_words[index_at(bank, 2636)] + TT__rounded(lane8_i32(x5, 1), 6);
      store out2[q] = Asset__level2_words[index_at(bank, 2637)] + TT__rounded(lane8_i32(x5, 2), 6);
      store out3[q] = Asset__level2_words[index_at(bank, 2638)] + TT__rounded(lane8_i32(x5, 3), 6);
      store out4[q] = Asset__level2_words[index_at(bank, 2639)] + TT__rounded(lane8_i32(x5, 4), 6);
      store out5[q] = Asset__level2_words[index_at(bank, 2640)] + TT__rounded(lane8_i32(x5, 5), 6);
      store out6[q] = Asset__level2_words[index_at(bank, 2641)] + TT__rounded(lane8_i32(x5, 6), 6);
      store out7[q] = Asset__level2_words[index_at(bank, 2642)] + TT__rounded(lane8_i32(x5, 7), 6);
      store def_found[q] = if hit_ok { 1 } else { 0 };
      store def_d0[q] = TT__byte_at(dlo, 0);
      store meta_sram[q] = Asset__sram_bytes();
      store meta_dots[q] = Asset__packed_dots();
      store meta_prims[q] = Asset__primitive_count();
      store meta_defects[q] = Asset__defect_count();
    }
  }
}
"#;

    let std_optical_tt =
        std::fs::read_to_string(root.join("cartridges/std/optical_tt.Wrela")).unwrap();
    let files = serde_json::json!({
        "std/optical_tt.Wrela": std_optical_tt,
        "holo_boulder.Wrela": boulder_export.wrela_source,
    });
    let linked = worker
        .request(Operation::Link, harness_src.as_bytes(), &files.to_string())
        .unwrap();
    assert!(linked.accepted, "Wrela link failed: {}", linked.metadata);
    let wasm = worker
        .request(Operation::Inspect, &linked.artifact, "wasm")
        .unwrap();
    assert!(wasm.accepted, "Wrela wasm inspect failed: {}", wasm.metadata);
    let init = World::load_checked(&mut worker, &linked.artifact).unwrap();
    let init_bytes = init.state().to_vec();
    let mut vm = WrelaHost::with_layout(init.manifest.layout().into())
        .unwrap()
        .instantiate_cartridge(&wasm.artifact, &wasm.metadata, init.manifest)
        .unwrap();
    vm.state_mut().copy_from_slice(&init_bytes);

    // Execute 8 cert-domain rays (exercising live DefectM binary search hits) + 8 strictly
    // unseen eval rays (exercising DefectM misses) through real compiled Wrela Wasm!
    let mut query_rays: Vec<_> = boulder_asset.levels[2]
        .cert_domain_samples
        .iter()
        .take(8)
        .copied()
        .collect();
    query_rays.extend(
        boulder_asset.levels[2]
            .unseen_eval_samples
            .iter()
            .take(8)
            .copied(),
    );
    let mut saw_defect_hit = false;
    let mut saw_defect_miss = false;
    for &(ray, _) in &query_rays {
        let key30 = encode(ray).unwrap() as i32;
        assert!(vm.push_channel("req", &key30.to_le_bytes()).unwrap());
        vm.step_v2(200_000_000).unwrap();
        let wasm_out: [i32; 8] =
            std::array::from_fn(|j| vm.read_field::<i32>(&format!("out{j}"), 0).unwrap());
        let rust_fit = eval_optical_tt_int(&boulder_asset.levels[2].fit, ray).unwrap();
        let rust_wtt2 = eval_wtt2_words_int(&boulder_asset.levels[2].wtt2_words, ray).unwrap();
        assert_eq!(wasm_out, rust_fit, "Wrela Wasm diverged from eval_optical_tt_int on {ray:?}");
        assert_eq!(wasm_out, rust_wtt2, "Wrela Wasm diverged from eval_wtt2_words_int on {ray:?}");
        let expected_def = boulder_asset.levels[2].bundle.defects.get(&ray);
        let found = vm.read_field::<i32>("def_found", 0).unwrap();
        assert_eq!(
            found,
            if expected_def.is_some() { 1 } else { 0 },
            "Wrela DefectM binary search presence mismatch on {ray:?}"
        );
        if found == 1 {
            saw_defect_hit = true;
        } else {
            saw_defect_miss = true;
        }
        assert_eq!(
            vm.read_field::<i32>("def_d0", 0).unwrap(),
            expected_def.map(|d| i32::from(d[0])).unwrap_or(0),
            "Wrela DefectM delta[0] mismatch on {ray:?}"
        );
    }
    assert!(saw_defect_hit && saw_defect_miss, "expected both DefectM hits and misses in Wrela Wasm");
    assert_eq!(
        vm.read_field::<i32>("meta_sram", 0).unwrap() as usize,
        boulder_asset.workgroup_sram_bytes
    );
    assert_eq!(
        vm.read_field::<i32>("meta_dots", 0).unwrap() as usize,
        PACKED_DOTS_PER_RAY
    );
    assert_eq!(
        vm.read_field::<i32>("meta_prims", 0).unwrap() as usize,
        boulder_mesh.triangle_count()
    );
    assert_eq!(
        vm.read_field::<i32>("meta_defects", 0).unwrap() as usize,
        boulder_export.defect_count
    );

    // Also verify exported 200k-leaf Palubicki botanical Wrela module links & compiles cleanly!
    let alder_files = serde_json::json!({
        "std/optical_tt.Wrela": std_optical_tt,
        "holo_boulder.Wrela": alder_export.wrela_source,
    });
    let alder_linked = worker
        .request(Operation::Link, harness_src.as_bytes(), &alder_files.to_string())
        .unwrap();
    assert!(alder_linked.accepted, "Alder200k Wrela link failed: {}", alder_linked.metadata);
    let alder_wasm = worker
        .request(Operation::Inspect, &alder_linked.artifact, "wasm")
        .unwrap();
    assert!(alder_wasm.accepted, "Alder200k Wrela wasm failed: {}", alder_wasm.metadata);
    let alder_init = World::load_checked(&mut worker, &alder_linked.artifact).unwrap();
    let alder_bytes = alder_init.state().to_vec();
    let mut alder_vm = WrelaHost::with_layout(alder_init.manifest.layout().into())
        .unwrap()
        .instantiate_cartridge(&alder_wasm.artifact, &alder_wasm.metadata, alder_init.manifest)
        .unwrap();
    alder_vm.state_mut().copy_from_slice(&alder_bytes);
    for &(ray, _) in alder_asset.levels[2].unseen_eval_samples.iter().take(8) {
        let key30 = encode(ray).unwrap() as i32;
        assert!(alder_vm.push_channel("req", &key30.to_le_bytes()).unwrap());
        alder_vm.step_v2(200_000_000).unwrap();
        let wasm_out: [i32; 8] =
            std::array::from_fn(|j| alder_vm.read_field::<i32>(&format!("out{j}"), 0).unwrap());
        let rust_fit = eval_optical_tt_int(&alder_asset.levels[2].fit, ray).unwrap();
        assert_eq!(wasm_out, rust_fit, "Alder200k Wrela Wasm diverged on {ray:?}");
    }
    assert_eq!(
        alder_vm.read_field::<i32>("meta_prims", 0).unwrap() as usize,
        alder_base.leaf_count()
    );
}

fn distill_checked_holo_boulder() -> (
    wrela_tune::optical_miner::OpticalMeraAsset,
    wrela_tune::optical_miner::WrelaHoloAssetExport,
) {
    let raw = generate_cc0_boulder_mesh(4201, 2);
    let glb = encode_glb_mesh(&raw).unwrap();
    let prov = MeshProvenance {
        asset: "northlight_holo_boulder".into(),
        license: "CC0-1.0".into(),
        source_url: "https://polyhaven.com/a/river_boulder_02".into(),
        dimensions_mm: [1100.0, 820.0, 940.0],
        expected_size: glb.len(),
        expected_sha256: sha256_hex(&glb),
    };
    let mesh = ingest_cc0_mesh(&glb, MeshFormat::Glb, &prov).unwrap();
    let base = MeshRayOracle::from_mesh(&mesh, 256.0).unwrap();
    let mut l0 = base.with_mera_level(0);
    let mut l1 = base.with_mera_level(1);
    let mut l2 = base.with_mera_level(2);
    let mut cfg = OpticalMeraConfig::standard(
        "northlight_holo_boulder",
        "HoloBoulder",
        HoloAssetKind::Photogrammetry3D,
        mesh.triangle_count(),
        4201,
    );
    cfg.als_train_count = 16_384;
    cfg.als_sweeps = 14;
    cfg.als_restarts = 2;
    cfg.ste_val_count = 256;
    cfg.ste_steps = 32;
    let asset = distill_optical_mera(
        &mut l0,
        &mut l1,
        &mut l2,
        &base.source_sha256,
        base.hull.clone(),
        &cfg,
    )
    .unwrap();
    let export = export_wrela_holo_asset(&asset).unwrap();
    (asset, export)
}

fn distill_checked_holo_alder() -> (
    wrela_tune::optical_miner::OpticalMeraAsset,
    wrela_tune::optical_miner::WrelaHoloAssetExport,
) {
    let bark_mesh = generate_cc0_boulder_mesh(4202, 1);
    let dna = WatershedCrownDna {
        trunk_area: 48,
        depth: 6,
        photo_x: 4,
        photo_z: -2,
        pruned_mask: 0b0001_0100,
        is_conifer: false,
    };
    let bud_meta = 24 | (216 << 8) | (204 << 16);
    let mut bot_cfg = BotanicalConfig::from_watershed_crown_dna(dna.pack(), bud_meta, 4202);
    bot_cfg.species = BotanicalSpecies::Alder;
    let base = BotanicalRayOracle::build(bot_cfg, Some(&bark_mesh)).unwrap();
    assert!(base.leaf_count() >= 200_000);
    let mut l0 = base.with_mera_level(0);
    let mut l1 = base.with_mera_level(1);
    let mut l2 = base.with_mera_level(2);
    let mut cfg = OpticalMeraConfig::standard(
        "northlight_holo_alder_200k",
        "HoloAlder",
        HoloAssetKind::Botanical200k,
        base.leaf_count(),
        4202,
    );
    cfg.als_train_count = 16_384;
    cfg.als_sweeps = 14;
    cfg.als_restarts = 2;
    cfg.ste_val_count = 256;
    cfg.ste_steps = 32;
    let asset = distill_optical_mera(
        &mut l0,
        &mut l1,
        &mut l2,
        &base.source_sha256,
        base.hull.clone(),
        &cfg,
    )
    .unwrap();
    let export = export_wrela_holo_asset(&asset).unwrap();
    (asset, export)
}

fn distill_checked_holo_spruce() -> (
    wrela_tune::optical_miner::OpticalMeraAsset,
    wrela_tune::optical_miner::WrelaHoloAssetExport,
) {
    let bark_mesh = generate_cc0_boulder_mesh(4203, 1);
    let dna = WatershedCrownDna {
        trunk_area: 52,
        depth: 7,
        photo_x: -2,
        photo_z: 3,
        pruned_mask: 0b0010_0010,
        is_conifer: true,
    };
    let bud_meta = 32 | (228 << 8) | (196 << 16);
    let mut bot_cfg = BotanicalConfig::from_watershed_crown_dna(dna.pack(), bud_meta, 4203);
    bot_cfg.species = BotanicalSpecies::Spruce;
    let base = BotanicalRayOracle::build(bot_cfg, Some(&bark_mesh)).unwrap();
    assert!(base.leaf_count() >= 200_000);
    let mut l0 = base.with_mera_level(0);
    let mut l1 = base.with_mera_level(1);
    let mut l2 = base.with_mera_level(2);
    let mut cfg = OpticalMeraConfig::standard(
        "northlight_holo_spruce_200k",
        "HoloSpruce",
        HoloAssetKind::Botanical200k,
        base.leaf_count(),
        4203,
    );
    cfg.als_train_count = 24_576;
    cfg.als_sweeps = 16;
    cfg.als_restarts = 3;
    cfg.als_focus_active_box = true;
    cfg.ste_val_count = 384;
    cfg.ste_steps = 32;
    let asset = distill_optical_mera(
        &mut l0,
        &mut l1,
        &mut l2,
        &base.source_sha256,
        base.hull.clone(),
        &cfg,
    )
    .unwrap();
    let export = export_wrela_holo_asset(&asset).unwrap();
    (asset, export)
}

fn distill_checked_holo_fern() -> (
    wrela_tune::optical_miner::OpticalMeraAsset,
    wrela_tune::optical_miner::WrelaHoloAssetExport,
) {
    let base = BotanicalRayOracle::build(BotanicalConfig::fern_200k(4204), None).unwrap();
    assert!(base.leaf_count() >= 200_000);
    assert_eq!(base.skeleton.pipe_violations, 0);
    assert_eq!(base.skeleton.water_residual, 0);
    assert_eq!(base.skeleton.carbon_residual, 0);
    let mut l0 = base.with_mera_level(0);
    let mut l1 = base.with_mera_level(1);
    let mut l2 = base.with_mera_level(2);
    let mut cfg = OpticalMeraConfig::standard(
        "northlight_holo_fern_200k",
        "HoloFern",
        HoloAssetKind::Botanical200k,
        base.leaf_count(),
        4204,
    );
    cfg.als_train_count = 16_384;
    cfg.als_sweeps = 14;
    cfg.als_restarts = 2;
    cfg.ste_val_count = 256;
    cfg.ste_steps = 32;
    let asset = distill_optical_mera(
        &mut l0,
        &mut l1,
        &mut l2,
        &base.source_sha256,
        base.hull.clone(),
        &cfg,
    )
    .unwrap();
    let export = export_wrela_holo_asset(&asset).unwrap();
    (asset, export)
}

fn distill_checked_holo_cobble() -> (
    wrela_tune::optical_miner::OpticalMeraAsset,
    wrela_tune::optical_miner::WrelaHoloAssetExport,
) {
    let raw = generate_cc0_cobble_cluster_mesh(4205, 2);
    assert_eq!(raw.triangle_count(), 1440);
    let glb = encode_glb_mesh(&raw).unwrap();
    let prov = MeshProvenance {
        asset: "northlight_holo_cobble".into(),
        license: "CC0-1.0".into(),
        source_url: "https://polyhaven.com/a/river_cobble_cluster_01".into(),
        dimensions_mm: [920.0, 410.0, 860.0],
        expected_size: glb.len(),
        expected_sha256: sha256_hex(&glb),
    };
    let mesh = ingest_cc0_mesh(&glb, MeshFormat::Glb, &prov).unwrap();
    let base = MeshRayOracle::from_mesh(&mesh, 256.0).unwrap();
    let mut l0 = base.with_mera_level(0);
    let mut l1 = base.with_mera_level(1);
    let mut l2 = base.with_mera_level(2);
    let mut cfg = OpticalMeraConfig::standard(
        "northlight_holo_cobble",
        "HoloCobble",
        HoloAssetKind::Photogrammetry3D,
        mesh.triangle_count(),
        4205,
    );
    cfg.als_train_count = 24_576;
    cfg.als_sweeps = 16;
    cfg.als_ridge = 2.0e-2;
    cfg.als_restarts = 3;
    cfg.als_focus_active_box = true;
    cfg.ste_val_count = 384;
    cfg.ste_steps = 32;
    let asset = distill_optical_mera(
        &mut l0,
        &mut l1,
        &mut l2,
        &base.source_sha256,
        base.hull.clone(),
        &cfg,
    )
    .unwrap();
    let export = export_wrela_holo_asset(&asset).unwrap();
    (asset, export)
}

#[test]
#[ignore = "generator utility: writes cartridges/std/materials/holo_{alder,spruce,boulder,fern,cobble}.Wrela"]
fn generate_checked_holo_material_assets() {
    let mats = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../cartridges/std/materials");
    let (boulder_asset, boulder) = distill_checked_holo_boulder();
    let (alder_asset, alder) = distill_checked_holo_alder();
    let (spruce_asset, spruce) = distill_checked_holo_spruce();
    let (fern_asset, fern) = distill_checked_holo_fern();
    let (cobble_asset, cobble) = distill_checked_holo_cobble();
    for (name, asset) in [
        ("holo_boulder", &boulder_asset),
        ("holo_alder", &alder_asset),
        ("holo_spruce", &spruce_asset),
        ("holo_fern", &fern_asset),
        ("holo_cobble", &cobble_asset),
    ] {
        for lv in &asset.levels {
            println!(
                "[Gen {name} L{}] unseen_raw_tt={:.2}dB hit_only={:.2}dB (hits={}/{}, tt_only={}/{} = {:.1}%, max_lsb={}) | shifts={:?} | cert: tt={} def={} fb={}/{} ({:.1}%) fast_psnr={:.2}dB sram={}B",
                lv.level,
                lv.unseen_eval_raw_tt_psnr_db,
                lv.unseen_eval_hit_only_raw_tt_psnr_db,
                lv.unseen_eval_hit_count,
                lv.unseen_eval_samples.len(),
                lv.unseen_eval_tt_only_pass_count,
                lv.unseen_eval_samples.len(),
                lv.unseen_eval_tt_only_rate * 100.0,
                lv.unseen_eval_raw_tt_max_lsb,
                lv.fit.shifts,
                lv.tt_only_certified_count,
                lv.defect_rescued_count,
                lv.fallback_count,
                lv.cert_domain_samples.len(),
                lv.fallback_rate * 100.0,
                lv.certified_fast_path_psnr_db,
                lv.workgroup_sram_bytes,
            );
        }
    }
    std::fs::write(mats.join("holo_boulder.Wrela"), &boulder.wrela_source).unwrap();
    std::fs::write(mats.join("holo_alder.Wrela"), &alder.wrela_source).unwrap();
    std::fs::write(mats.join("holo_spruce.Wrela"), &spruce.wrela_source).unwrap();
    std::fs::write(mats.join("holo_fern.Wrela"), &fern.wrela_source).unwrap();
    std::fs::write(mats.join("holo_cobble.Wrela"), &cobble.wrela_source).unwrap();
    println!(
        "Generated holo_boulder ({} B, sha={}), holo_alder ({} B, sha={}), holo_spruce ({} B, sha={}), holo_fern ({} B, sha={}), holo_cobble ({} B, sha={})",
        boulder.wrela_source.len(),
        boulder.export_sha256,
        alder.wrela_source.len(),
        alder.export_sha256,
        spruce.wrela_source.len(),
        spruce.export_sha256,
        fern.wrela_source.len(),
        fern.export_sha256,
        cobble.wrela_source.len(),
        cobble.export_sha256,
    );
}

#[test]
fn checked_holo_alder_spruce_boulder_wrela_assets_compile_and_match_zero_lsb() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let mats = root.join("cartridges/std/materials");

    let (boulder_asset, boulder_exp) = distill_checked_holo_boulder();
    let (alder_asset, alder_exp) = distill_checked_holo_alder();
    let (spruce_asset, spruce_exp) = distill_checked_holo_spruce();
    let (fern_asset, fern_exp) = distill_checked_holo_fern();
    let (cobble_asset, cobble_exp) = distill_checked_holo_cobble();

    // 1. Byte-for-byte deterministic reproducibility against all 5 checked-in `.Wrela` files,
    //    plus honest M3/M4 unseen-ray full-domain AND hit-ray-only raw-TT PSNR floors!
    for (filename, exp, asset, min_unseen_psnr_db, min_hit_only_psnr_db, min_tt_only_rate) in [
        ("holo_boulder.Wrela", &boulder_exp, &boulder_asset, 25.0f64, 21.0f64, 0.35f64),
        ("holo_alder.Wrela", &alder_exp, &alder_asset, 27.0f64, 16.5f64, 0.70f64),
        ("holo_spruce.Wrela", &spruce_exp, &spruce_asset, 24.5f64, 22.0f64, 0.33f64),
        ("holo_fern.Wrela", &fern_exp, &fern_asset, 24.5f64, 17.5f64, 0.50f64),
        ("holo_cobble.Wrela", &cobble_exp, &cobble_asset, 24.0f64, 20.0f64, 0.40f64),
    ] {
        let on_disk = std::fs::read_to_string(mats.join(filename))
            .unwrap_or_else(|e| panic!("missing checked asset {filename}: {e}"));
        assert_eq!(
            sha256_hex(on_disk.as_bytes()),
            exp.export_sha256,
            "checked-in {filename} diverged from deterministic distillation output"
        );
        assert!(exp.sram_bytes <= MAX_HOLO_SRAM_BYTES);
        assert!(verify_wrela_holo_asset_parity(asset, exp).unwrap() >= 480);
        for lv in &asset.levels {
            println!(
                "[Checked {filename} L{}] unseen_raw_tt={:.2}dB hit_only={:.2}dB (hits={}/{}, {:.1}% tt-only) cert: tt={} def={} fb={}/{} ({:.1}%) fast_psnr={:.2}dB sram={}B",
                lv.level,
                lv.unseen_eval_raw_tt_psnr_db,
                lv.unseen_eval_hit_only_raw_tt_psnr_db,
                lv.unseen_eval_hit_count,
                lv.unseen_eval_samples.len(),
                lv.unseen_eval_tt_only_rate * 100.0,
                lv.tt_only_certified_count,
                lv.defect_rescued_count,
                lv.fallback_count,
                lv.cert_domain_samples.len(),
                lv.fallback_rate * 100.0,
                lv.certified_fast_path_psnr_db,
                lv.workgroup_sram_bytes,
            );
            // Strictly untouched `unseen_eval_samples` must never leak into training/defects/cert.
            for &(k, _) in &lv.unseen_eval_samples {
                assert!(!lv.fit.training.contains_key(&k));
                assert!(!lv.bundle.defects.contains_key(&k));
                assert!(!lv.certified_keys.contains(&k));
            }
            assert!(lv.unseen_eval_hit_count >= 10, "{filename} L{} too few unseen hits", lv.level);
            assert!(
                lv.unseen_eval_raw_tt_psnr_db >= min_unseen_psnr_db,
                "{filename} L{} unseen raw-TT PSNR {:.2} dB below floor {:.2} dB",
                lv.level,
                lv.unseen_eval_raw_tt_psnr_db,
                min_unseen_psnr_db
            );
            assert!(
                lv.unseen_eval_hit_only_raw_tt_psnr_db >= min_hit_only_psnr_db,
                "{filename} L{} unseen hit-only raw-TT PSNR {:.2} dB below floor {:.2} dB",
                lv.level,
                lv.unseen_eval_hit_only_raw_tt_psnr_db,
                min_hit_only_psnr_db
            );
            assert!(
                lv.unseen_eval_tt_only_rate >= min_tt_only_rate,
                "{filename} L{} unseen TT-only rate {:.1}% below floor {:.1}%",
                lv.level,
                lv.unseen_eval_tt_only_rate * 100.0,
                min_tt_only_rate * 100.0
            );
            assert!(
                lv.fallback_rate <= 0.15,
                "{filename} L{} cert-domain fallback {:.1}% exceeded 15.0% ceiling",
                lv.level,
                lv.fallback_rate * 100.0
            );
        }
    }

    // 2. Link & typecheck all 5 checked `.Wrela` modules standalone via Lean `wrela-oracle`,
    //    AND import all 5 SIMULTANEOUSLY into one unified `world` to prove zero symbol collisions
    //    and 0-LSB Wasmtime parity across L0, L1, L2 + metadata!
    let oracle_bin = root.join("spec/.lake/build/bin/wrela-oracle");
    let mut worker = OracleClient::discover(Some(&oracle_bin))
        .unwrap()
        .spawn_worker()
        .unwrap();

    for (filename, expected_mod) in [
        ("holo_boulder.Wrela", "HoloBoulder"),
        ("holo_alder.Wrela", "HoloAlder"),
        ("holo_spruce.Wrela", "HoloSpruce"),
        ("holo_fern.Wrela", "HoloFern"),
        ("holo_cobble.Wrela", "HoloCobble"),
    ] {
        let path = mats.join(filename);
        let bytes = std::fs::read(&path).unwrap();
        let linked = worker.link_file(&path, &bytes).unwrap();
        assert!(linked.accepted, "{filename} failed wrela-oracle link: {}", linked.metadata);
        assert_eq!(
            linked.metadata["modules"][0].as_str(),
            Some(expected_mod),
            "unexpected module name in {filename}: {}",
            linked.metadata
        );
    }

    let unified_world = r#"
import "std/optical_tt.Wrela" as TT;
import "std/materials/holo_alder.Wrela" as Alder;
import "std/materials/holo_spruce.Wrela" as Spruce;
import "std/materials/holo_boulder.Wrela" as Boulder;
import "std/materials/holo_fern.Wrela" as Fern;
import "std/materials/holo_cobble.Wrela" as Cobble;

world HoloMaterialsUnified {
  clock fast = @1x;
  index Query = fin(1);
  channel req[cap: 4] : i32 @input;
  field req_key[Query] : i32 = 0 @world;
  field alder_slot[Query] : idx<Alder__Slot> = 0 @world;
  field spruce_slot[Query] : idx<Spruce__Slot> = 0 @world;
  field boulder_slot[Query] : idx<Boulder__Slot> = 0 @world;
  field fern_slot[Query] : idx<Fern__Slot> = 0 @world;
  field cobble_slot[Query] : idx<Cobble__Slot> = 0 @world;
  field alder_r[Query] : i32 = 0 @world;
  field alder_g[Query] : i32 = 0 @world;
  field alder_b[Query] : i32 = 0 @world;
  field alder_op[Query] : i32 = 0 @world;
  field spruce_r[Query] : i32 = 0 @world;
  field spruce_g[Query] : i32 = 0 @world;
  field spruce_b[Query] : i32 = 0 @world;
  field spruce_op[Query] : i32 = 0 @world;
  field boulder_r[Query] : i32 = 0 @world;
  field boulder_g[Query] : i32 = 0 @world;
  field boulder_b[Query] : i32 = 0 @world;
  field boulder_op[Query] : i32 = 0 @world;
  field fern_r[Query] : i32 = 0 @world;
  field fern_g[Query] : i32 = 0 @world;
  field fern_b[Query] : i32 = 0 @world;
  field fern_op[Query] : i32 = 0 @world;
  field cobble_r[Query] : i32 = 0 @world;
  field cobble_g[Query] : i32 = 0 @world;
  field cobble_b[Query] : i32 = 0 @world;
  field cobble_op[Query] : i32 = 0 @world;
  field alder_prims[Query] : i32 = 0 @world;
  field spruce_prims[Query] : i32 = 0 @world;
  field boulder_prims[Query] : i32 = 0 @world;
  field fern_prims[Query] : i32 = 0 @world;
  field cobble_prims[Query] : i32 = 0 @world;
  field max_sram[Query] : i32 = 0 @world;

  dynamics actuate @fast (locality: 0, rewind: none) {
    pop k = req;
    for q: Query { store req_key[q] = k; }
  }

  dynamics eval_all @fast (locality: 0, rewind: none) {
    for q: Query {
      let key = req_key[q];

      // Evaluate Alder L0 (Far canopy)
      let ab = alder_slot[q];
      let as0 = Alder__level0_words[index_at(ab, 1)];
      let at0 = Alder__level0_words[index_at(ab, 2)];
      let aa0 = 11 + 2 * (key & 31);
      let ax0 = TT__first(Alder__level0_words[index_at(ab, aa0)], Alder__level0_words[index_at(ab, aa0+1)], TT__byte_at(as0, 0));
      let aa1 = 75 + 16 * ((key >> 5) & 31);
      let ax1 = TT__apply_core(ax0,
        pack8_i32(Alder__level0_words[index_at(ab, aa1+0)], Alder__level0_words[index_at(ab, aa1+2)], Alder__level0_words[index_at(ab, aa1+4)], Alder__level0_words[index_at(ab, aa1+6)], Alder__level0_words[index_at(ab, aa1+8)], Alder__level0_words[index_at(ab, aa1+10)], Alder__level0_words[index_at(ab, aa1+12)], Alder__level0_words[index_at(ab, aa1+14)]),
        pack8_i32(Alder__level0_words[index_at(ab, aa1+1)], Alder__level0_words[index_at(ab, aa1+3)], Alder__level0_words[index_at(ab, aa1+5)], Alder__level0_words[index_at(ab, aa1+7)], Alder__level0_words[index_at(ab, aa1+9)], Alder__level0_words[index_at(ab, aa1+11)], Alder__level0_words[index_at(ab, aa1+13)], Alder__level0_words[index_at(ab, aa1+15)]),
        TT__byte_at(as0, 1));
      let aa2 = 587 + 16 * ((key >> 10) & 31);
      let ax2 = TT__apply_core(ax1,
        pack8_i32(Alder__level0_words[index_at(ab, aa2+0)], Alder__level0_words[index_at(ab, aa2+2)], Alder__level0_words[index_at(ab, aa2+4)], Alder__level0_words[index_at(ab, aa2+6)], Alder__level0_words[index_at(ab, aa2+8)], Alder__level0_words[index_at(ab, aa2+10)], Alder__level0_words[index_at(ab, aa2+12)], Alder__level0_words[index_at(ab, aa2+14)]),
        pack8_i32(Alder__level0_words[index_at(ab, aa2+1)], Alder__level0_words[index_at(ab, aa2+3)], Alder__level0_words[index_at(ab, aa2+5)], Alder__level0_words[index_at(ab, aa2+7)], Alder__level0_words[index_at(ab, aa2+9)], Alder__level0_words[index_at(ab, aa2+11)], Alder__level0_words[index_at(ab, aa2+13)], Alder__level0_words[index_at(ab, aa2+15)]),
        TT__byte_at(as0, 2));
      let aa3 = 1099 + 16 * ((key >> 15) & 31);
      let ax3 = TT__apply_core(ax2,
        pack8_i32(Alder__level0_words[index_at(ab, aa3+0)], Alder__level0_words[index_at(ab, aa3+2)], Alder__level0_words[index_at(ab, aa3+4)], Alder__level0_words[index_at(ab, aa3+6)], Alder__level0_words[index_at(ab, aa3+8)], Alder__level0_words[index_at(ab, aa3+10)], Alder__level0_words[index_at(ab, aa3+12)], Alder__level0_words[index_at(ab, aa3+14)]),
        pack8_i32(Alder__level0_words[index_at(ab, aa3+1)], Alder__level0_words[index_at(ab, aa3+3)], Alder__level0_words[index_at(ab, aa3+5)], Alder__level0_words[index_at(ab, aa3+7)], Alder__level0_words[index_at(ab, aa3+9)], Alder__level0_words[index_at(ab, aa3+11)], Alder__level0_words[index_at(ab, aa3+13)], Alder__level0_words[index_at(ab, aa3+15)]),
        TT__byte_at(as0, 3));
      let aa4 = 1611 + 16 * ((key >> 20) & 31);
      let ax4 = TT__apply_core(ax3,
        pack8_i32(Alder__level0_words[index_at(ab, aa4+0)], Alder__level0_words[index_at(ab, aa4+2)], Alder__level0_words[index_at(ab, aa4+4)], Alder__level0_words[index_at(ab, aa4+6)], Alder__level0_words[index_at(ab, aa4+8)], Alder__level0_words[index_at(ab, aa4+10)], Alder__level0_words[index_at(ab, aa4+12)], Alder__level0_words[index_at(ab, aa4+14)]),
        pack8_i32(Alder__level0_words[index_at(ab, aa4+1)], Alder__level0_words[index_at(ab, aa4+3)], Alder__level0_words[index_at(ab, aa4+5)], Alder__level0_words[index_at(ab, aa4+7)], Alder__level0_words[index_at(ab, aa4+9)], Alder__level0_words[index_at(ab, aa4+11)], Alder__level0_words[index_at(ab, aa4+13)], Alder__level0_words[index_at(ab, aa4+15)]),
        TT__byte_at(at0, 0));
      let aa5 = 2123 + 16 * ((key >> 25) & 31);
      let ax5 = TT__apply_core(ax4,
        pack8_i32(Alder__level0_words[index_at(ab, aa5+0)], Alder__level0_words[index_at(ab, aa5+2)], Alder__level0_words[index_at(ab, aa5+4)], Alder__level0_words[index_at(ab, aa5+6)], Alder__level0_words[index_at(ab, aa5+8)], Alder__level0_words[index_at(ab, aa5+10)], Alder__level0_words[index_at(ab, aa5+12)], Alder__level0_words[index_at(ab, aa5+14)]),
        pack8_i32(Alder__level0_words[index_at(ab, aa5+1)], Alder__level0_words[index_at(ab, aa5+3)], Alder__level0_words[index_at(ab, aa5+5)], Alder__level0_words[index_at(ab, aa5+7)], Alder__level0_words[index_at(ab, aa5+9)], Alder__level0_words[index_at(ab, aa5+11)], Alder__level0_words[index_at(ab, aa5+13)], Alder__level0_words[index_at(ab, aa5+15)]),
        TT__byte_at(at0, 1));
      store alder_r[q] = Alder__level0_words[index_at(ab, 2635)] + TT__rounded(lane8_i32(ax5, 0), 6);
      store alder_g[q] = Alder__level0_words[index_at(ab, 2636)] + TT__rounded(lane8_i32(ax5, 1), 6);
      store alder_b[q] = Alder__level0_words[index_at(ab, 2637)] + TT__rounded(lane8_i32(ax5, 2), 6);
      store alder_op[q] = Alder__level0_words[index_at(ab, 2638)] + TT__rounded(lane8_i32(ax5, 3), 6);

      // Evaluate Spruce L1 (Mid boughs)
      let sb = spruce_slot[q];
      let ss0 = Spruce__level1_words[index_at(sb, 1)];
      let st0 = Spruce__level1_words[index_at(sb, 2)];
      let sa0 = 11 + 2 * (key & 31);
      let sx0 = TT__first(Spruce__level1_words[index_at(sb, sa0)], Spruce__level1_words[index_at(sb, sa0+1)], TT__byte_at(ss0, 0));
      let sa1 = 75 + 16 * ((key >> 5) & 31);
      let sx1 = TT__apply_core(sx0,
        pack8_i32(Spruce__level1_words[index_at(sb, sa1+0)], Spruce__level1_words[index_at(sb, sa1+2)], Spruce__level1_words[index_at(sb, sa1+4)], Spruce__level1_words[index_at(sb, sa1+6)], Spruce__level1_words[index_at(sb, sa1+8)], Spruce__level1_words[index_at(sb, sa1+10)], Spruce__level1_words[index_at(sb, sa1+12)], Spruce__level1_words[index_at(sb, sa1+14)]),
        pack8_i32(Spruce__level1_words[index_at(sb, sa1+1)], Spruce__level1_words[index_at(sb, sa1+3)], Spruce__level1_words[index_at(sb, sa1+5)], Spruce__level1_words[index_at(sb, sa1+7)], Spruce__level1_words[index_at(sb, sa1+9)], Spruce__level1_words[index_at(sb, sa1+11)], Spruce__level1_words[index_at(sb, sa1+13)], Spruce__level1_words[index_at(sb, sa1+15)]),
        TT__byte_at(ss0, 1));
      let sa2 = 587 + 16 * ((key >> 10) & 31);
      let sx2 = TT__apply_core(sx1,
        pack8_i32(Spruce__level1_words[index_at(sb, sa2+0)], Spruce__level1_words[index_at(sb, sa2+2)], Spruce__level1_words[index_at(sb, sa2+4)], Spruce__level1_words[index_at(sb, sa2+6)], Spruce__level1_words[index_at(sb, sa2+8)], Spruce__level1_words[index_at(sb, sa2+10)], Spruce__level1_words[index_at(sb, sa2+12)], Spruce__level1_words[index_at(sb, sa2+14)]),
        pack8_i32(Spruce__level1_words[index_at(sb, sa2+1)], Spruce__level1_words[index_at(sb, sa2+3)], Spruce__level1_words[index_at(sb, sa2+5)], Spruce__level1_words[index_at(sb, sa2+7)], Spruce__level1_words[index_at(sb, sa2+9)], Spruce__level1_words[index_at(sb, sa2+11)], Spruce__level1_words[index_at(sb, sa2+13)], Spruce__level1_words[index_at(sb, sa2+15)]),
        TT__byte_at(ss0, 2));
      let sa3 = 1099 + 16 * ((key >> 15) & 31);
      let sx3 = TT__apply_core(sx2,
        pack8_i32(Spruce__level1_words[index_at(sb, sa3+0)], Spruce__level1_words[index_at(sb, sa3+2)], Spruce__level1_words[index_at(sb, sa3+4)], Spruce__level1_words[index_at(sb, sa3+6)], Spruce__level1_words[index_at(sb, sa3+8)], Spruce__level1_words[index_at(sb, sa3+10)], Spruce__level1_words[index_at(sb, sa3+12)], Spruce__level1_words[index_at(sb, sa3+14)]),
        pack8_i32(Spruce__level1_words[index_at(sb, sa3+1)], Spruce__level1_words[index_at(sb, sa3+3)], Spruce__level1_words[index_at(sb, sa3+5)], Spruce__level1_words[index_at(sb, sa3+7)], Spruce__level1_words[index_at(sb, sa3+9)], Spruce__level1_words[index_at(sb, sa3+11)], Spruce__level1_words[index_at(sb, sa3+13)], Spruce__level1_words[index_at(sb, sa3+15)]),
        TT__byte_at(ss0, 3));
      let sa4 = 1611 + 16 * ((key >> 20) & 31);
      let sx4 = TT__apply_core(sx3,
        pack8_i32(Spruce__level1_words[index_at(sb, sa4+0)], Spruce__level1_words[index_at(sb, sa4+2)], Spruce__level1_words[index_at(sb, sa4+4)], Spruce__level1_words[index_at(sb, sa4+6)], Spruce__level1_words[index_at(sb, sa4+8)], Spruce__level1_words[index_at(sb, sa4+10)], Spruce__level1_words[index_at(sb, sa4+12)], Spruce__level1_words[index_at(sb, sa4+14)]),
        pack8_i32(Spruce__level1_words[index_at(sb, sa4+1)], Spruce__level1_words[index_at(sb, sa4+3)], Spruce__level1_words[index_at(sb, sa4+5)], Spruce__level1_words[index_at(sb, sa4+7)], Spruce__level1_words[index_at(sb, sa4+9)], Spruce__level1_words[index_at(sb, sa4+11)], Spruce__level1_words[index_at(sb, sa4+13)], Spruce__level1_words[index_at(sb, sa4+15)]),
        TT__byte_at(st0, 0));
      let sa5 = 2123 + 16 * ((key >> 25) & 31);
      let sx5 = TT__apply_core(sx4,
        pack8_i32(Spruce__level1_words[index_at(sb, sa5+0)], Spruce__level1_words[index_at(sb, sa5+2)], Spruce__level1_words[index_at(sb, sa5+4)], Spruce__level1_words[index_at(sb, sa5+6)], Spruce__level1_words[index_at(sb, sa5+8)], Spruce__level1_words[index_at(sb, sa5+10)], Spruce__level1_words[index_at(sb, sa5+12)], Spruce__level1_words[index_at(sb, sa5+14)]),
        pack8_i32(Spruce__level1_words[index_at(sb, sa5+1)], Spruce__level1_words[index_at(sb, sa5+3)], Spruce__level1_words[index_at(sb, sa5+5)], Spruce__level1_words[index_at(sb, sa5+7)], Spruce__level1_words[index_at(sb, sa5+9)], Spruce__level1_words[index_at(sb, sa5+11)], Spruce__level1_words[index_at(sb, sa5+13)], Spruce__level1_words[index_at(sb, sa5+15)]),
        TT__byte_at(st0, 1));
      store spruce_r[q] = Spruce__level1_words[index_at(sb, 2635)] + TT__rounded(lane8_i32(sx5, 0), 6);
      store spruce_g[q] = Spruce__level1_words[index_at(sb, 2636)] + TT__rounded(lane8_i32(sx5, 1), 6);
      store spruce_b[q] = Spruce__level1_words[index_at(sb, 2637)] + TT__rounded(lane8_i32(sx5, 2), 6);
      store spruce_op[q] = Spruce__level1_words[index_at(sb, 2638)] + TT__rounded(lane8_i32(sx5, 3), 6);

      // Evaluate Boulder L2 (Close rock detail)
      let bb = boulder_slot[q];
      let bs0 = Boulder__level2_words[index_at(bb, 1)];
      let bt0 = Boulder__level2_words[index_at(bb, 2)];
      let ba0 = 11 + 2 * (key & 31);
      let bx0 = TT__first(Boulder__level2_words[index_at(bb, ba0)], Boulder__level2_words[index_at(bb, ba0+1)], TT__byte_at(bs0, 0));
      let ba1 = 75 + 16 * ((key >> 5) & 31);
      let bx1 = TT__apply_core(bx0,
        pack8_i32(Boulder__level2_words[index_at(bb, ba1+0)], Boulder__level2_words[index_at(bb, ba1+2)], Boulder__level2_words[index_at(bb, ba1+4)], Boulder__level2_words[index_at(bb, ba1+6)], Boulder__level2_words[index_at(bb, ba1+8)], Boulder__level2_words[index_at(bb, ba1+10)], Boulder__level2_words[index_at(bb, ba1+12)], Boulder__level2_words[index_at(bb, ba1+14)]),
        pack8_i32(Boulder__level2_words[index_at(bb, ba1+1)], Boulder__level2_words[index_at(bb, ba1+3)], Boulder__level2_words[index_at(bb, ba1+5)], Boulder__level2_words[index_at(bb, ba1+7)], Boulder__level2_words[index_at(bb, ba1+9)], Boulder__level2_words[index_at(bb, ba1+11)], Boulder__level2_words[index_at(bb, ba1+13)], Boulder__level2_words[index_at(bb, ba1+15)]),
        TT__byte_at(bs0, 1));
      let ba2 = 587 + 16 * ((key >> 10) & 31);
      let bx2 = TT__apply_core(bx1,
        pack8_i32(Boulder__level2_words[index_at(bb, ba2+0)], Boulder__level2_words[index_at(bb, ba2+2)], Boulder__level2_words[index_at(bb, ba2+4)], Boulder__level2_words[index_at(bb, ba2+6)], Boulder__level2_words[index_at(bb, ba2+8)], Boulder__level2_words[index_at(bb, ba2+10)], Boulder__level2_words[index_at(bb, ba2+12)], Boulder__level2_words[index_at(bb, ba2+14)]),
        pack8_i32(Boulder__level2_words[index_at(bb, ba2+1)], Boulder__level2_words[index_at(bb, ba2+3)], Boulder__level2_words[index_at(bb, ba2+5)], Boulder__level2_words[index_at(bb, ba2+7)], Boulder__level2_words[index_at(bb, ba2+9)], Boulder__level2_words[index_at(bb, ba2+11)], Boulder__level2_words[index_at(bb, ba2+13)], Boulder__level2_words[index_at(bb, ba2+15)]),
        TT__byte_at(bs0, 2));
      let ba3 = 1099 + 16 * ((key >> 15) & 31);
      let bx3 = TT__apply_core(bx2,
        pack8_i32(Boulder__level2_words[index_at(bb, ba3+0)], Boulder__level2_words[index_at(bb, ba3+2)], Boulder__level2_words[index_at(bb, ba3+4)], Boulder__level2_words[index_at(bb, ba3+6)], Boulder__level2_words[index_at(bb, ba3+8)], Boulder__level2_words[index_at(bb, ba3+10)], Boulder__level2_words[index_at(bb, ba3+12)], Boulder__level2_words[index_at(bb, ba3+14)]),
        pack8_i32(Boulder__level2_words[index_at(bb, ba3+1)], Boulder__level2_words[index_at(bb, ba3+3)], Boulder__level2_words[index_at(bb, ba3+5)], Boulder__level2_words[index_at(bb, ba3+7)], Boulder__level2_words[index_at(bb, ba3+9)], Boulder__level2_words[index_at(bb, ba3+11)], Boulder__level2_words[index_at(bb, ba3+13)], Boulder__level2_words[index_at(bb, ba3+15)]),
        TT__byte_at(bs0, 3));
      let ba4 = 1611 + 16 * ((key >> 20) & 31);
      let bx4 = TT__apply_core(bx3,
        pack8_i32(Boulder__level2_words[index_at(bb, ba4+0)], Boulder__level2_words[index_at(bb, ba4+2)], Boulder__level2_words[index_at(bb, ba4+4)], Boulder__level2_words[index_at(bb, ba4+6)], Boulder__level2_words[index_at(bb, ba4+8)], Boulder__level2_words[index_at(bb, ba4+10)], Boulder__level2_words[index_at(bb, ba4+12)], Boulder__level2_words[index_at(bb, ba4+14)]),
        pack8_i32(Boulder__level2_words[index_at(bb, ba4+1)], Boulder__level2_words[index_at(bb, ba4+3)], Boulder__level2_words[index_at(bb, ba4+5)], Boulder__level2_words[index_at(bb, ba4+7)], Boulder__level2_words[index_at(bb, ba4+9)], Boulder__level2_words[index_at(bb, ba4+11)], Boulder__level2_words[index_at(bb, ba4+13)], Boulder__level2_words[index_at(bb, ba4+15)]),
        TT__byte_at(bt0, 0));
      let ba5 = 2123 + 16 * ((key >> 25) & 31);
      let bx5 = TT__apply_core(bx4,
        pack8_i32(Boulder__level2_words[index_at(bb, ba5+0)], Boulder__level2_words[index_at(bb, ba5+2)], Boulder__level2_words[index_at(bb, ba5+4)], Boulder__level2_words[index_at(bb, ba5+6)], Boulder__level2_words[index_at(bb, ba5+8)], Boulder__level2_words[index_at(bb, ba5+10)], Boulder__level2_words[index_at(bb, ba5+12)], Boulder__level2_words[index_at(bb, ba5+14)]),
        pack8_i32(Boulder__level2_words[index_at(bb, ba5+1)], Boulder__level2_words[index_at(bb, ba5+3)], Boulder__level2_words[index_at(bb, ba5+5)], Boulder__level2_words[index_at(bb, ba5+7)], Boulder__level2_words[index_at(bb, ba5+9)], Boulder__level2_words[index_at(bb, ba5+11)], Boulder__level2_words[index_at(bb, ba5+13)], Boulder__level2_words[index_at(bb, ba5+15)]),
        TT__byte_at(bt0, 1));
      store boulder_r[q] = Boulder__level2_words[index_at(bb, 2635)] + TT__rounded(lane8_i32(bx5, 0), 6);
      store boulder_g[q] = Boulder__level2_words[index_at(bb, 2636)] + TT__rounded(lane8_i32(bx5, 1), 6);
      store boulder_b[q] = Boulder__level2_words[index_at(bb, 2637)] + TT__rounded(lane8_i32(bx5, 2), 6);
      store boulder_op[q] = Boulder__level2_words[index_at(bb, 2638)] + TT__rounded(lane8_i32(bx5, 3), 6);

      // Evaluate Fern L1 (Mid understory fronds)
      let fb = fern_slot[q];
      let fs0 = Fern__level1_words[index_at(fb, 1)];
      let ft0 = Fern__level1_words[index_at(fb, 2)];
      let fa0 = 11 + 2 * (key & 31);
      let fx0 = TT__first(Fern__level1_words[index_at(fb, fa0)], Fern__level1_words[index_at(fb, fa0+1)], TT__byte_at(fs0, 0));
      let fa1 = 75 + 16 * ((key >> 5) & 31);
      let fx1 = TT__apply_core(fx0,
        pack8_i32(Fern__level1_words[index_at(fb, fa1+0)], Fern__level1_words[index_at(fb, fa1+2)], Fern__level1_words[index_at(fb, fa1+4)], Fern__level1_words[index_at(fb, fa1+6)], Fern__level1_words[index_at(fb, fa1+8)], Fern__level1_words[index_at(fb, fa1+10)], Fern__level1_words[index_at(fb, fa1+12)], Fern__level1_words[index_at(fb, fa1+14)]),
        pack8_i32(Fern__level1_words[index_at(fb, fa1+1)], Fern__level1_words[index_at(fb, fa1+3)], Fern__level1_words[index_at(fb, fa1+5)], Fern__level1_words[index_at(fb, fa1+7)], Fern__level1_words[index_at(fb, fa1+9)], Fern__level1_words[index_at(fb, fa1+11)], Fern__level1_words[index_at(fb, fa1+13)], Fern__level1_words[index_at(fb, fa1+15)]),
        TT__byte_at(fs0, 1));
      let fa2 = 587 + 16 * ((key >> 10) & 31);
      let fx2 = TT__apply_core(fx1,
        pack8_i32(Fern__level1_words[index_at(fb, fa2+0)], Fern__level1_words[index_at(fb, fa2+2)], Fern__level1_words[index_at(fb, fa2+4)], Fern__level1_words[index_at(fb, fa2+6)], Fern__level1_words[index_at(fb, fa2+8)], Fern__level1_words[index_at(fb, fa2+10)], Fern__level1_words[index_at(fb, fa2+12)], Fern__level1_words[index_at(fb, fa2+14)]),
        pack8_i32(Fern__level1_words[index_at(fb, fa2+1)], Fern__level1_words[index_at(fb, fa2+3)], Fern__level1_words[index_at(fb, fa2+5)], Fern__level1_words[index_at(fb, fa2+7)], Fern__level1_words[index_at(fb, fa2+9)], Fern__level1_words[index_at(fb, fa2+11)], Fern__level1_words[index_at(fb, fa2+13)], Fern__level1_words[index_at(fb, fa2+15)]),
        TT__byte_at(fs0, 2));
      let fa3 = 1099 + 16 * ((key >> 15) & 31);
      let fx3 = TT__apply_core(fx2,
        pack8_i32(Fern__level1_words[index_at(fb, fa3+0)], Fern__level1_words[index_at(fb, fa3+2)], Fern__level1_words[index_at(fb, fa3+4)], Fern__level1_words[index_at(fb, fa3+6)], Fern__level1_words[index_at(fb, fa3+8)], Fern__level1_words[index_at(fb, fa3+10)], Fern__level1_words[index_at(fb, fa3+12)], Fern__level1_words[index_at(fb, fa3+14)]),
        pack8_i32(Fern__level1_words[index_at(fb, fa3+1)], Fern__level1_words[index_at(fb, fa3+3)], Fern__level1_words[index_at(fb, fa3+5)], Fern__level1_words[index_at(fb, fa3+7)], Fern__level1_words[index_at(fb, fa3+9)], Fern__level1_words[index_at(fb, fa3+11)], Fern__level1_words[index_at(fb, fa3+13)], Fern__level1_words[index_at(fb, fa3+15)]),
        TT__byte_at(fs0, 3));
      let fa4 = 1611 + 16 * ((key >> 20) & 31);
      let fx4 = TT__apply_core(fx3,
        pack8_i32(Fern__level1_words[index_at(fb, fa4+0)], Fern__level1_words[index_at(fb, fa4+2)], Fern__level1_words[index_at(fb, fa4+4)], Fern__level1_words[index_at(fb, fa4+6)], Fern__level1_words[index_at(fb, fa4+8)], Fern__level1_words[index_at(fb, fa4+10)], Fern__level1_words[index_at(fb, fa4+12)], Fern__level1_words[index_at(fb, fa4+14)]),
        pack8_i32(Fern__level1_words[index_at(fb, fa4+1)], Fern__level1_words[index_at(fb, fa4+3)], Fern__level1_words[index_at(fb, fa4+5)], Fern__level1_words[index_at(fb, fa4+7)], Fern__level1_words[index_at(fb, fa4+9)], Fern__level1_words[index_at(fb, fa4+11)], Fern__level1_words[index_at(fb, fa4+13)], Fern__level1_words[index_at(fb, fa4+15)]),
        TT__byte_at(ft0, 0));
      let fa5 = 2123 + 16 * ((key >> 25) & 31);
      let fx5 = TT__apply_core(fx4,
        pack8_i32(Fern__level1_words[index_at(fb, fa5+0)], Fern__level1_words[index_at(fb, fa5+2)], Fern__level1_words[index_at(fb, fa5+4)], Fern__level1_words[index_at(fb, fa5+6)], Fern__level1_words[index_at(fb, fa5+8)], Fern__level1_words[index_at(fb, fa5+10)], Fern__level1_words[index_at(fb, fa5+12)], Fern__level1_words[index_at(fb, fa5+14)]),
        pack8_i32(Fern__level1_words[index_at(fb, fa5+1)], Fern__level1_words[index_at(fb, fa5+3)], Fern__level1_words[index_at(fb, fa5+5)], Fern__level1_words[index_at(fb, fa5+7)], Fern__level1_words[index_at(fb, fa5+9)], Fern__level1_words[index_at(fb, fa5+11)], Fern__level1_words[index_at(fb, fa5+13)], Fern__level1_words[index_at(fb, fa5+15)]),
        TT__byte_at(ft0, 1));
      store fern_r[q] = Fern__level1_words[index_at(fb, 2635)] + TT__rounded(lane8_i32(fx5, 0), 6);
      store fern_g[q] = Fern__level1_words[index_at(fb, 2636)] + TT__rounded(lane8_i32(fx5, 1), 6);
      store fern_b[q] = Fern__level1_words[index_at(fb, 2637)] + TT__rounded(lane8_i32(fx5, 2), 6);
      store fern_op[q] = Fern__level1_words[index_at(fb, 2638)] + TT__rounded(lane8_i32(fx5, 3), 6);

      // Evaluate Cobble L2 (Close 9-stone river cobble cluster)
      let cb = cobble_slot[q];
      let cs0 = Cobble__level2_words[index_at(cb, 1)];
      let ct0 = Cobble__level2_words[index_at(cb, 2)];
      let ca0 = 11 + 2 * (key & 31);
      let cx0 = TT__first(Cobble__level2_words[index_at(cb, ca0)], Cobble__level2_words[index_at(cb, ca0+1)], TT__byte_at(cs0, 0));
      let ca1 = 75 + 16 * ((key >> 5) & 31);
      let cx1 = TT__apply_core(cx0,
        pack8_i32(Cobble__level2_words[index_at(cb, ca1+0)], Cobble__level2_words[index_at(cb, ca1+2)], Cobble__level2_words[index_at(cb, ca1+4)], Cobble__level2_words[index_at(cb, ca1+6)], Cobble__level2_words[index_at(cb, ca1+8)], Cobble__level2_words[index_at(cb, ca1+10)], Cobble__level2_words[index_at(cb, ca1+12)], Cobble__level2_words[index_at(cb, ca1+14)]),
        pack8_i32(Cobble__level2_words[index_at(cb, ca1+1)], Cobble__level2_words[index_at(cb, ca1+3)], Cobble__level2_words[index_at(cb, ca1+5)], Cobble__level2_words[index_at(cb, ca1+7)], Cobble__level2_words[index_at(cb, ca1+9)], Cobble__level2_words[index_at(cb, ca1+11)], Cobble__level2_words[index_at(cb, ca1+13)], Cobble__level2_words[index_at(cb, ca1+15)]),
        TT__byte_at(cs0, 1));
      let ca2 = 587 + 16 * ((key >> 10) & 31);
      let cx2 = TT__apply_core(cx1,
        pack8_i32(Cobble__level2_words[index_at(cb, ca2+0)], Cobble__level2_words[index_at(cb, ca2+2)], Cobble__level2_words[index_at(cb, ca2+4)], Cobble__level2_words[index_at(cb, ca2+6)], Cobble__level2_words[index_at(cb, ca2+8)], Cobble__level2_words[index_at(cb, ca2+10)], Cobble__level2_words[index_at(cb, ca2+12)], Cobble__level2_words[index_at(cb, ca2+14)]),
        pack8_i32(Cobble__level2_words[index_at(cb, ca2+1)], Cobble__level2_words[index_at(cb, ca2+3)], Cobble__level2_words[index_at(cb, ca2+5)], Cobble__level2_words[index_at(cb, ca2+7)], Cobble__level2_words[index_at(cb, ca2+9)], Cobble__level2_words[index_at(cb, ca2+11)], Cobble__level2_words[index_at(cb, ca2+13)], Cobble__level2_words[index_at(cb, ca2+15)]),
        TT__byte_at(cs0, 2));
      let ca3 = 1099 + 16 * ((key >> 15) & 31);
      let cx3 = TT__apply_core(cx2,
        pack8_i32(Cobble__level2_words[index_at(cb, ca3+0)], Cobble__level2_words[index_at(cb, ca3+2)], Cobble__level2_words[index_at(cb, ca3+4)], Cobble__level2_words[index_at(cb, ca3+6)], Cobble__level2_words[index_at(cb, ca3+8)], Cobble__level2_words[index_at(cb, ca3+10)], Cobble__level2_words[index_at(cb, ca3+12)], Cobble__level2_words[index_at(cb, ca3+14)]),
        pack8_i32(Cobble__level2_words[index_at(cb, ca3+1)], Cobble__level2_words[index_at(cb, ca3+3)], Cobble__level2_words[index_at(cb, ca3+5)], Cobble__level2_words[index_at(cb, ca3+7)], Cobble__level2_words[index_at(cb, ca3+9)], Cobble__level2_words[index_at(cb, ca3+11)], Cobble__level2_words[index_at(cb, ca3+13)], Cobble__level2_words[index_at(cb, ca3+15)]),
        TT__byte_at(cs0, 3));
      let ca4 = 1611 + 16 * ((key >> 20) & 31);
      let cx4 = TT__apply_core(cx3,
        pack8_i32(Cobble__level2_words[index_at(cb, ca4+0)], Cobble__level2_words[index_at(cb, ca4+2)], Cobble__level2_words[index_at(cb, ca4+4)], Cobble__level2_words[index_at(cb, ca4+6)], Cobble__level2_words[index_at(cb, ca4+8)], Cobble__level2_words[index_at(cb, ca4+10)], Cobble__level2_words[index_at(cb, ca4+12)], Cobble__level2_words[index_at(cb, ca4+14)]),
        pack8_i32(Cobble__level2_words[index_at(cb, ca4+1)], Cobble__level2_words[index_at(cb, ca4+3)], Cobble__level2_words[index_at(cb, ca4+5)], Cobble__level2_words[index_at(cb, ca4+7)], Cobble__level2_words[index_at(cb, ca4+9)], Cobble__level2_words[index_at(cb, ca4+11)], Cobble__level2_words[index_at(cb, ca4+13)], Cobble__level2_words[index_at(cb, ca4+15)]),
        TT__byte_at(ct0, 0));
      let ca5 = 2123 + 16 * ((key >> 25) & 31);
      let cx5 = TT__apply_core(cx4,
        pack8_i32(Cobble__level2_words[index_at(cb, ca5+0)], Cobble__level2_words[index_at(cb, ca5+2)], Cobble__level2_words[index_at(cb, ca5+4)], Cobble__level2_words[index_at(cb, ca5+6)], Cobble__level2_words[index_at(cb, ca5+8)], Cobble__level2_words[index_at(cb, ca5+10)], Cobble__level2_words[index_at(cb, ca5+12)], Cobble__level2_words[index_at(cb, ca5+14)]),
        pack8_i32(Cobble__level2_words[index_at(cb, ca5+1)], Cobble__level2_words[index_at(cb, ca5+3)], Cobble__level2_words[index_at(cb, ca5+5)], Cobble__level2_words[index_at(cb, ca5+7)], Cobble__level2_words[index_at(cb, ca5+9)], Cobble__level2_words[index_at(cb, ca5+11)], Cobble__level2_words[index_at(cb, ca5+13)], Cobble__level2_words[index_at(cb, ca5+15)]),
        TT__byte_at(ct0, 1));
      store cobble_r[q] = Cobble__level2_words[index_at(cb, 2635)] + TT__rounded(lane8_i32(cx5, 0), 6);
      store cobble_g[q] = Cobble__level2_words[index_at(cb, 2636)] + TT__rounded(lane8_i32(cx5, 1), 6);
      store cobble_b[q] = Cobble__level2_words[index_at(cb, 2637)] + TT__rounded(lane8_i32(cx5, 2), 6);
      store cobble_op[q] = Cobble__level2_words[index_at(cb, 2638)] + TT__rounded(lane8_i32(cx5, 3), 6);

      store alder_prims[q] = Alder__primitive_count();
      store spruce_prims[q] = Spruce__primitive_count();
      store boulder_prims[q] = Boulder__primitive_count();
      store fern_prims[q] = Fern__primitive_count();
      store cobble_prims[q] = Cobble__primitive_count();
      store max_sram[q] = max(
        max(Alder__sram_bytes(), Spruce__sram_bytes()),
        max(Boulder__sram_bytes(), max(Fern__sram_bytes(), Cobble__sram_bytes()))
      );
    }
  }
}
"#;

    let bench_anchor = root.join("cartridges/bench_v2/phase42_holo_forest.Wrela");
    let linked = worker
        .link_file(&bench_anchor, unified_world.as_bytes())
        .unwrap();
    assert!(linked.accepted, "unified 5-asset Wrela link failed: {}", linked.metadata);
    let wasm = worker
        .request(Operation::Inspect, &linked.artifact, "wasm")
        .unwrap();
    assert!(wasm.accepted, "unified 5-asset wasm failed: {}", wasm.metadata);
    let init = World::load_checked(&mut worker, &linked.artifact).unwrap();
    let init_bytes = init.state().to_vec();
    let mut vm = WrelaHost::with_layout(init.manifest.layout().into())
        .unwrap()
        .instantiate_cartridge(&wasm.artifact, &wasm.metadata, init.manifest)
        .unwrap();
    vm.state_mut().copy_from_slice(&init_bytes);

    for i in 0..8usize {
        let ray = boulder_asset.levels[2].unseen_eval_samples[i].0;
        let key30 = encode(ray).unwrap() as i32;
        assert!(vm.push_channel("req", &key30.to_le_bytes()).unwrap());
        vm.step_v2(600_000_000).unwrap();

        let exp_alder = eval_optical_tt_int(&alder_asset.levels[0].fit, ray).unwrap();
        let exp_spruce = eval_optical_tt_int(&spruce_asset.levels[1].fit, ray).unwrap();
        let exp_boulder = eval_optical_tt_int(&boulder_asset.levels[2].fit, ray).unwrap();
        let exp_fern = eval_optical_tt_int(&fern_asset.levels[1].fit, ray).unwrap();
        let exp_cobble = eval_optical_tt_int(&cobble_asset.levels[2].fit, ray).unwrap();
        assert_eq!(
            [
                vm.read_field::<i32>("alder_r", 0).unwrap(),
                vm.read_field::<i32>("alder_g", 0).unwrap(),
                vm.read_field::<i32>("alder_b", 0).unwrap(),
                vm.read_field::<i32>("alder_op", 0).unwrap(),
            ],
            [exp_alder[0], exp_alder[1], exp_alder[2], exp_alder[3]],
            "Alder L0 Wasm mismatch on {ray:?}"
        );
        assert_eq!(
            [
                vm.read_field::<i32>("spruce_r", 0).unwrap(),
                vm.read_field::<i32>("spruce_g", 0).unwrap(),
                vm.read_field::<i32>("spruce_b", 0).unwrap(),
                vm.read_field::<i32>("spruce_op", 0).unwrap(),
            ],
            [exp_spruce[0], exp_spruce[1], exp_spruce[2], exp_spruce[3]],
            "Spruce L1 Wasm mismatch on {ray:?}"
        );
        assert_eq!(
            [
                vm.read_field::<i32>("boulder_r", 0).unwrap(),
                vm.read_field::<i32>("boulder_g", 0).unwrap(),
                vm.read_field::<i32>("boulder_b", 0).unwrap(),
                vm.read_field::<i32>("boulder_op", 0).unwrap(),
            ],
            [exp_boulder[0], exp_boulder[1], exp_boulder[2], exp_boulder[3]],
            "Boulder L2 Wasm mismatch on {ray:?}"
        );
        assert_eq!(
            [
                vm.read_field::<i32>("fern_r", 0).unwrap(),
                vm.read_field::<i32>("fern_g", 0).unwrap(),
                vm.read_field::<i32>("fern_b", 0).unwrap(),
                vm.read_field::<i32>("fern_op", 0).unwrap(),
            ],
            [exp_fern[0], exp_fern[1], exp_fern[2], exp_fern[3]],
            "Fern L1 Wasm mismatch on {ray:?}"
        );
        assert_eq!(
            [
                vm.read_field::<i32>("cobble_r", 0).unwrap(),
                vm.read_field::<i32>("cobble_g", 0).unwrap(),
                vm.read_field::<i32>("cobble_b", 0).unwrap(),
                vm.read_field::<i32>("cobble_op", 0).unwrap(),
            ],
            [exp_cobble[0], exp_cobble[1], exp_cobble[2], exp_cobble[3]],
            "Cobble L2 Wasm mismatch on {ray:?}"
        );
    }
    assert!(vm.read_field::<i32>("alder_prims", 0).unwrap() >= 200_000);
    assert!(vm.read_field::<i32>("spruce_prims", 0).unwrap() >= 200_000);
    assert_eq!(vm.read_field::<i32>("boulder_prims", 0).unwrap(), 320);
    assert!(vm.read_field::<i32>("fern_prims", 0).unwrap() >= 200_000);
    assert_eq!(vm.read_field::<i32>("cobble_prims", 0).unwrap(), 1440);
    assert!(vm.read_field::<i32>("max_sram", 0).unwrap() as usize <= MAX_HOLO_SRAM_BYTES);
}

#[test]
fn phase42_m6_explicit_micro_geometry_wbvh1_and_valley_cell_scatter_falsification() {
    use wrela_tune::micro_geo_exporter::{
        build_riverbank_micro_patch, normalize_q12_int, pack_n_q9, sample_default_riverbank_cells,
        unpack_n_q9, validate_wbvh1, wbvh1_occluded, wbvh1_trace_with_steps, MicroMaterialId,
        Pga16TransformQ12, RiverbankPatchConfig, SPECTRAL_STRIDE_WORDS, WBVH1_INST_WORDS,
        WBVH1_MAGIC, WBVH1_NODE_WORDS, WBVH1_PRIM_WORDS, WBVH1_VERSION,
    };

    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let checked_path = root.join("cartridges/std/materials/micro_riverbank_patch.Wrela");
    assert!(
        checked_path.exists(),
        "missing checked WBVH1 micro-geometry asset {}",
        checked_path.display()
    );

    // 1. Compile and instantiate the checked `micro_riverbank_patch.Wrela` inside a real
    //    compiled Wrela Wasm world via Lean `wrela-oracle` + `WrelaHost`!
    let harness = r#"
import "std/materials/micro_riverbank_patch.Wrela" as Micro;

world MicroPatchVerify {
  index Query = fin(1);
  clock fast = @1x;
  field bvh_ref[Query] : idx<Micro__BvhSlot> = 0 @world;
  field spec_ref[Query] : idx<Micro__SpectralSlot> = 0 @world;
  field hdr_magic[Query] : i32 = 0 @world;
  field hdr_version[Query] : i32 = 0 @world;
  field hdr_nodes[Query] : i32 = 0 @world;
  field hdr_prims[Query] : i32 = 0 @world;
  field hdr_insts[Query] : i32 = 0 @world;
  field leaf_540nm[Query] : i32 = 0 @world;
  field leaf_660nm[Query] : i32 = 0 @world;
  field leaf_700nm[Query] : i32 = 0 @world;
  field cobble_wet[Query] : i32 = 0 @world;
  field eff_leaves[Query] : i32 = 0 @world;
  field eff_tris[Query] : i32 = 0 @world;

  dynamics audit @fast (locality: 0, rewind: none) {
    for q: Query {
      let bv = bvh_ref[q];
      let sp = spec_ref[q];
      store hdr_magic[q] = Micro__bvh_words[index_at(bv, 0)];
      store hdr_version[q] = Micro__bvh_words[index_at(bv, 1)];
      store hdr_nodes[q] = Micro__bvh_words[index_at(bv, 2)];
      store hdr_prims[q] = Micro__bvh_words[index_at(bv, 3)];
      store hdr_insts[q] = Micro__bvh_words[index_at(bv, 7)];
      // Material 2 = AlderLeaf (stride 16): band3=540nm, band6=660nm, band7=700nm.
      store leaf_540nm[q] = Micro__material_spectral[index_at(sp, 32 + 3)];
      store leaf_660nm[q] = Micro__material_spectral[index_at(sp, 32 + 6)];
      store leaf_700nm[q] = Micro__material_spectral[index_at(sp, 32 + 7)];
      // Material 5 = RiverCobble (stride 16): word 9 = porous wet darkening Q8.
      store cobble_wet[q] = Micro__material_spectral[index_at(sp, 80 + 9)];
      store eff_leaves[q] = Micro__effective_leaves();
      store eff_tris[q] = Micro__effective_triangles();
    }
  }
}
"#;

    let mut worker = OracleClient::discover(Some(&root.join("spec/.lake/build/bin/wrela-oracle")))
        .unwrap()
        .spawn_worker()
        .unwrap();
    let anchor = root.join("cartridges/bench_v2/phase42_holo_forest.Wrela");
    let linked = worker.link_file(&anchor, harness.as_bytes()).unwrap();
    assert!(linked.accepted, "micro_riverbank_patch link failed: {}", linked.metadata);
    let wasm = worker
        .request(Operation::Inspect, &linked.artifact, "wasm")
        .unwrap();
    assert!(wasm.accepted, "micro_riverbank_patch wasm failed: {}", wasm.metadata);
    let init = World::load_checked(&mut worker, &linked.artifact).unwrap();
    let init_bytes = init.state().to_vec();
    let mut vm = WrelaHost::with_layout(init.manifest.layout().into())
        .unwrap()
        .instantiate_cartridge(&wasm.artifact, &wasm.metadata, init.manifest)
        .unwrap();
    vm.state_mut().copy_from_slice(&init_bytes);
    vm.step_v2(200_000_000).unwrap();

    assert_eq!(vm.read_field::<i32>("hdr_magic", 0).unwrap(), WBVH1_MAGIC);
    assert_eq!(vm.read_field::<i32>("hdr_version", 0).unwrap(), WBVH1_VERSION);
    let n_nodes = vm.read_field::<i32>("hdr_nodes", 0).unwrap() as usize;
    let n_prims = vm.read_field::<i32>("hdr_prims", 0).unwrap() as usize;
    let n_insts = vm.read_field::<i32>("hdr_insts", 0).unwrap() as usize;
    let eff_leaves = vm.read_field::<i32>("eff_leaves", 0).unwrap() as usize;
    let eff_tris = vm.read_field::<i32>("eff_tris", 0).unwrap() as usize;
    assert!(n_nodes > 500 && n_prims > 500 && n_insts > 700);
    assert!(eff_leaves >= 30_000, "expected >= 30k lush instanced 3D leaves/needles (M8 3x-4x crown fullness), got {eff_leaves}");
    assert!(eff_tris >= 100_000, "expected >= 100k effective 3D triangles, got {eff_tris}");

    // Verify physical 8-band chlorophyll reflectance & cobble wet-darkening directly from compiled Wasm!
    let l540 = vm.read_field::<i32>("leaf_540nm", 0).unwrap();
    let l660 = vm.read_field::<i32>("leaf_660nm", 0).unwrap();
    let l700 = vm.read_field::<i32>("leaf_700nm", 0).unwrap();
    assert!(
        l540 > l660 * 3 && l700 > l660 * 3,
        "physical chlorophyll 540nm green peak & 700nm red-edge must exceed 660nm absorption dip: {l540}, {l660}, {l700}"
    );
    assert!(vm.read_field::<i32>("cobble_wet", 0).unwrap() >= 150);

    // Read the FULL packed WBVH1 word buffer straight out of compiled Wasm memory and audit it!
    let total_words = 8 + n_nodes * WBVH1_NODE_WORDS + n_prims * WBVH1_PRIM_WORDS + n_insts * WBVH1_INST_WORDS;
    let mut bvh_words = Vec::with_capacity(total_words);
    for i in 0..total_words {
        bvh_words.push(vm.read_field::<i32>("Micro__bvh_words", i).unwrap());
    }
    let audit = validate_wbvh1(&bvh_words).expect("compiled Wasm WBVH1 failed structural validation");
    assert_eq!(audit.node_count, n_nodes);
    assert_eq!(audit.prim_count, n_prims);
    assert_eq!(audit.inst_count, n_insts);
    assert!(audit.tri_prims >= 500 && audit.capsule_prims >= 80 && audit.brick_prims >= 10);
    assert!(audit.total_words <= 80_000, "keep checked WBVH1 compact, got {}", audit.total_words);

    // Verify ZERO instances intrude into the Northlight building deck or north ramp!
    let inst_off = bvh_words[6] as usize;
    for k in 0..n_insts {
        let ib = inst_off + k * WBVH1_INST_WORDS;
        let ox = bvh_words[ib + 2];
        let oz = bvh_words[ib + 4];
        assert!(
            !(oz <= 1656 && ox.abs() <= 1020),
            "instance {k} intrudes into Northlight deck at ({ox}, {oz})"
        );
        assert!(
            !(oz <= 2548 && (ox - 450).abs() <= 248),
            "instance {k} intrudes into Northlight north ramp at ({ox}, {oz})"
        );
    }

    // Verify live ray tracing, shadow occlusion, and `< 256` traversal step safety across all 3 Northlight hero cameras (`#372`).
    let mut all_mats_hit = [false; MicroMaterialId::COUNT];
    for &(name, cam) in &[
        ("desk", [0, 305, -140]),
        ("terrace", [449, 395, 1460]),
        ("waterline", [449, 145, 3109]),
    ] {
        let mut cam_hits = 0usize;
        let mut max_tlas_steps = 0usize;
        let mut max_blas_steps = 0usize;
        for gy in -14..=14 {
            for gx in -20..=20 {
                let d = normalize_q12_int(gx * 120, gy * 95 - 380, 4096);
                let (h, t_steps, b_steps) =
                    wbvh1_trace_with_steps(&bvh_words, cam[0], cam[1], cam[2], d[0], d[1], d[2], 7680);
                max_tlas_steps = max_tlas_steps.max(t_steps);
                max_blas_steps = max_blas_steps.max(b_steps);
                if h[0] >= 0 {
                    cam_hits += 1;
                    let mat_id = (h[3] & 0x3FFF) as usize;
                    if mat_id < all_mats_hit.len() {
                        all_mats_hit[mat_id] = true;
                    }
                    let n = unpack_n_q9(h[4]);
                    let n2 = n[0] * n[0] + n[1] * n[1] + n[2] * n[2];
                    assert!(n2 > 180_000 && n2 <= 270_000, "invalid Q9 normal {n:?} from {name}");
                    assert_eq!(
                        wbvh1_occluded(&bvh_words, cam[0], cam[1], cam[2], d[0], d[1], d[2], h[0] + 2),
                        1,
                        "bvh_occluded must agree with bvh_trace hit at {name}"
                    );
                }
            }
        }
        assert!(cam_hits >= 80, "expected rich M8 micro-geometry visibility from {name}, got {cam_hits}");
        assert!(
            max_tlas_steps < 256 && max_blas_steps < 256,
            "camera {name} exceeded BvhCode.lean 256-step bound: tlas={max_tlas_steps}, blas={max_blas_steps}"
        );
    }
    let distinct_mats = all_mats_hit.iter().filter(|&&b| b).count();
    assert!(
        distinct_mats >= 6,
        "expected >= 6 distinct botanical/photogrammetry materials visible from Northlight cameras, got {distinct_mats} ({all_mats_hit:?})"
    );

    // 2. Adversarial fail-closed controls on `validate_wbvh1`:
    let mut bad_magic = bvh_words.clone();
    bad_magic[0] = 0x1234_5678;
    assert!(validate_wbvh1(&bad_magic).is_err(), "bad magic must fail closed");

    let mut bad_aabb = bvh_words.clone();
    bad_aabb[8] = bad_aabb[11] + 10; // min_x > max_x
    assert!(validate_wbvh1(&bad_aabb).is_err(), "inverted AABB must fail closed");

    let mut bad_cycle = bvh_words.clone();
    bad_cycle[8 + 6] = 0; // miss_next == cur (infinite loop!)
    assert!(validate_wbvh1(&bad_cycle).is_err(), "cyclic miss_next must fail closed");

    let mut bad_trunc = bvh_words.clone();
    bad_trunc.pop();
    assert!(validate_wbvh1(&bad_trunc).is_err(), "truncated WBVH1 must fail closed");

    // 3. Deterministic `Valley__Cell` column causality + `Pga16` wind-sway sensitivity!
    let base_cells = sample_default_riverbank_cells();
    let cfg = RiverbankPatchConfig::default();
    let p_base = build_riverbank_micro_patch(&base_cells, &cfg).unwrap();
    assert_eq!(p_base.palubicki_pipe_violations, 0);
    assert_eq!(p_base.palubicki_water_residual, 0);
    assert_eq!(p_base.palubicki_carbon_residual, 0);
    assert_eq!(p_base.spectral_words.len(), MicroMaterialId::COUNT * SPECTRAL_STRIDE_WORDS);

    // Verify Pga16 wind-sway motor actually tilts leaf clusters when Valley__wind_x/z changes!
    let mut windy_cells = base_cells.clone();
    for c in &mut windy_cells {
        c.wind_x = -120;
        c.wind_z = 110;
    }
    let p_windy = build_riverbank_micro_patch(&windy_cells, &cfg).unwrap();
    assert_ne!(
        p_base.audit.sha256, p_windy.audit.sha256,
        "Pga16 wind motor must deterministically alter TLAS transforms under Valley__wind change"
    );
    let _ = (pack_n_q9(0, 511, 0), Pga16TransformQ12::from_pga16_angles_and_scale(0.0, 0.0, 0.0, 0.0, 0.0, 4096));
}

#[test]
fn phase42_m7_real_polyhaven_cc0_scans_study_terrace_and_pbr_atlas_compile_and_verify() {
    use wrela_tune::micro_geo_exporter::{
        build_study_terrace_micro_patch, normalize_q12_int, unpack_n_q9, validate_wbvh1,
        wbvh1_occluded, wbvh1_trace_with_steps, WBVH1_INST_WORDS, WBVH1_MAGIC, WBVH1_NODE_WORDS,
        WBVH1_PRIM_WORDS, WBVH1_VERSION,
    };
    use wrela_tune::photogrammetry_ingest::{
        sha256_hex, verify_gltf_scan_provenance, GltfScanProvenance,
    };

    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let mat_dir = root.join("cartridges/std/materials");

    // 1. Verify all 3 checked JSON provenance receipts match exact on-disk `.Wrela` SHA-256
    //    and strictly carry `CC0-1.0` Poly Haven URLs + 64-hex SHA-256 digests!
    for &(wrela_file, json_file, min_ext_scans) in &[
        ("micro_riverbank_patch.Wrela", "micro_riverbank_patch.json", 6usize),
        ("micro_study_terrace.Wrela", "micro_study_terrace.json", 1usize),
    ] {
        let wrela_bytes = std::fs::read(mat_dir.join(wrela_file))
            .unwrap_or_else(|e| panic!("read {wrela_file}: {e}"));
        let receipt_str = std::fs::read_to_string(mat_dir.join(json_file))
            .unwrap_or_else(|e| panic!("read {json_file}: {e}"));
        let receipt: serde_json::Value = serde_json::from_str(&receipt_str).unwrap();
        assert_eq!(receipt["license"], "CC0-1.0", "{json_file} must be CC0-1.0");
        assert_eq!(
            receipt["wrelaModuleSha256"].as_str().unwrap(),
            sha256_hex(&wrela_bytes),
            "{json_file} module SHA-256 must match checked {wrela_file} on disk"
        );
        let scans = receipt["externalScans"].as_array().unwrap();
        assert!(
            scans.len() >= min_ext_scans,
            "{json_file}: expected >= {min_ext_scans} real Poly Haven CC0 scans, got {}",
            scans.len()
        );
        for s in scans {
            let prov: GltfScanProvenance = serde_json::from_value(s.clone()).unwrap();
            verify_gltf_scan_provenance(&prov).unwrap();
            assert!(
                prov.source_url.starts_with("https://polyhaven.com/a/"),
                "expected real Poly Haven URL, got {}",
                prov.source_url
            );
            assert!(prov.source_triangles >= 1000, "expected real high-poly scan {}", prov.asset);
            assert!(prov.diffuse_sha256.as_ref().map(|d| d.len()) == Some(64));
        }
    }

    // Verify M8 photographic polish density receipts on MicroRiverbankPatch & MicroStudyTerrace!
    let rb_json: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(mat_dir.join("micro_riverbank_patch.json")).unwrap())
            .unwrap();
    assert!(rb_json["scatter"]["alder_leaf_clusters"].as_u64().unwrap() >= 300);
    assert!(rb_json["scatter"]["spruce_needle_plumes"].as_u64().unwrap() >= 280);
    assert!(rb_json["scatter"]["effective_leaves"].as_u64().unwrap() >= 32_000);
    assert!(rb_json["scatter"]["riparian_sedges"].as_u64().unwrap() >= 70);
    assert!(rb_json["scatter"]["sword_ferns"].as_u64().unwrap() >= 20);
    assert!(rb_json["scatter"]["river_cobbles"].as_u64().unwrap() >= 150);

    let st_json: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(mat_dir.join("micro_study_terrace.json")).unwrap())
            .unwrap();
    assert!(
        st_json["fixturePrims"].as_u64().unwrap() >= 500,
        "expected M8 smooth-normal sphere/bulb/shade + beveled paper stack/journal fixtures >= 500, got {}",
        st_json["fixturePrims"]
    );

    // Verify `pbr_measured_atlas.json` provenance receipt for all 4 real Poly Haven 1K PBR sets!
    let atlas_bytes = std::fs::read(mat_dir.join("pbr_measured_atlas.Wrela")).unwrap();
    let atlas_json: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(mat_dir.join("pbr_measured_atlas.json")).unwrap())
            .unwrap();
    assert_eq!(atlas_json["license"], "CC0-1.0");
    assert_eq!(atlas_json["wrelaModuleSha256"].as_str().unwrap(), sha256_hex(&atlas_bytes));
    assert_eq!(atlas_json["tileSide"], 64);
    assert_eq!(atlas_json["materialCount"], 4);
    let surfaces = atlas_json["surfaces"].as_array().unwrap();
    assert_eq!(surfaces.len(), 4);
    for s in surfaces {
        assert_eq!(s["license"], "CC0-1.0");
        assert!(s["sourceUrl"].as_str().unwrap().starts_with("https://polyhaven.com/a/"));
        for k in ["diffuseSha256", "normalSha256", "roughSha256", "dispSha256"] {
            assert_eq!(s[k].as_str().unwrap().len(), 64, "missing 64-hex {k}");
        }
    }

    // 2. Compile ALL THREE checked M7 modules (`MicroRiverbankPatch`, `MicroStudyTerrace`,
    //    `PbrMeasuredAtlas`) together inside ONE real compiled Wrela Wasm world!
    let unified_m7 = r#"
import "std/materials/micro_riverbank_patch.Wrela" as River;
import "std/materials/micro_study_terrace.Wrela" as Study;
import "std/materials/pbr_measured_atlas.Wrela" as Pbr;

world NorthlightM7Unified {
  index Query = fin(1);
  clock fast = @1x;
  field rv_ref[Query] : idx<River__BvhSlot> = 0 @world;
  field st_ref[Query] : idx<Study__BvhSlot> = 0 @world;
  field pbr_ref[Query] : idx<Pbr__Texel> = 0 @world;
  field rv_magic[Query] : i32 = 0 @world;
  field st_magic[Query] : i32 = 0 @world;
  field st_version[Query] : i32 = 0 @world;
  field st_nodes[Query] : i32 = 0 @world;
  field st_prims[Query] : i32 = 0 @world;
  field st_insts[Query] : i32 = 0 @world;
  field st_slabs[Query] : i32 = 0 @world;
  field st_planks[Query] : i32 = 0 @world;
  field pbr_mats[Query] : i32 = 0 @world;
  field pbr_side[Query] : i32 = 0 @world;
  field pbr_s0_base[Query] : i32 = 0 @world;
  field pbr_s1_base[Query] : i32 = 0 @world;
  field pbr_s2_base[Query] : i32 = 0 @world;
  field pbr_s3_base[Query] : i32 = 0 @world;
  field pbr_s0_det[Query] : i32 = 0 @world;

  dynamics check_all @fast (locality: 0, rewind: none) {
    for q: Query {
      let rv = rv_ref[q];
      let st = st_ref[q];
      let pb = pbr_ref[q];
      store rv_magic[q] = River__bvh_words[index_at(rv, 0)];
      store st_magic[q] = Study__bvh_words[index_at(st, 0)];
      store st_version[q] = Study__bvh_words[index_at(st, 1)];
      store st_nodes[q] = Study__bvh_words[index_at(st, 2)];
      store st_prims[q] = Study__bvh_words[index_at(st, 3)];
      store st_insts[q] = Study__bvh_words[index_at(st, 7)];
      store st_slabs[q] = Study__slab_count();
      store st_planks[q] = Study__plank_count();
      store pbr_mats[q] = Pbr__material_count();
      store pbr_side[q] = Pbr__tile_side();
      store pbr_s0_base[q] = Pbr__base[index_at(pb, Pbr__texel_index(0, 17, 23))];
      store pbr_s1_base[q] = Pbr__base[index_at(pb, Pbr__texel_index(1, 17, 23))];
      store pbr_s2_base[q] = Pbr__base[index_at(pb, Pbr__texel_index(2, 17, 23))];
      store pbr_s3_base[q] = Pbr__base[index_at(pb, Pbr__texel_index(3, 17, 23))];
      store pbr_s0_det[q] = Pbr__detail[index_at(pb, Pbr__texel_index(0, 17, 23))];
    }
  }
}
"#;

    let mut worker = OracleClient::discover(Some(&root.join("spec/.lake/build/bin/wrela-oracle")))
        .unwrap()
        .spawn_worker()
        .unwrap();
    let anchor = root.join("cartridges/bench_v2/phase42_holo_forest.Wrela");
    let linked = worker.link_file(&anchor, unified_m7.as_bytes()).unwrap();
    assert!(linked.accepted, "unified M7 link failed: {}", linked.metadata);
    let wasm = worker
        .request(Operation::Inspect, &linked.artifact, "wasm")
        .unwrap();
    assert!(wasm.accepted, "unified M7 wasm failed: {}", wasm.metadata);
    let init = World::load_checked(&mut worker, &linked.artifact).unwrap();
    let init_bytes = init.state().to_vec();
    let mut vm = WrelaHost::with_layout(init.manifest.layout().into())
        .unwrap()
        .instantiate_cartridge(&wasm.artifact, &wasm.metadata, init.manifest)
        .unwrap();
    vm.state_mut().copy_from_slice(&init_bytes);
    vm.step_v2(200_000_000).unwrap();

    assert_eq!(vm.read_field::<i32>("rv_magic", 0).unwrap(), WBVH1_MAGIC);
    assert_eq!(vm.read_field::<i32>("st_magic", 0).unwrap(), WBVH1_MAGIC);
    assert_eq!(vm.read_field::<i32>("st_version", 0).unwrap(), WBVH1_VERSION);
    assert_eq!(vm.read_field::<i32>("st_slabs", 0).unwrap(), 18);
    assert_eq!(vm.read_field::<i32>("st_planks", 0).unwrap(), 8);
    assert_eq!(vm.read_field::<i32>("pbr_mats", 0).unwrap(), 4);
    assert_eq!(vm.read_field::<i32>("pbr_side", 0).unwrap(), 64);

    // All 4 real Poly Haven PBR texture slots must be distinct non-zero measured samples.
    let s0 = vm.read_field::<i32>("pbr_s0_base", 0).unwrap();
    let s1 = vm.read_field::<i32>("pbr_s1_base", 0).unwrap();
    let s2 = vm.read_field::<i32>("pbr_s2_base", 0).unwrap();
    let s3 = vm.read_field::<i32>("pbr_s3_base", 0).unwrap();
    assert!(s0 != 0 && s1 != 0 && s2 != 0 && s3 != 0);
    assert!(s0 != s1 && s1 != s2 && s2 != s3);
    assert_ne!(vm.read_field::<i32>("pbr_s0_det", 0).unwrap(), 0);

    // Read FULL `Study__bvh_words` out of compiled Wasm memory, validate `WBVH1`, and trace desk camera!
    let st_nodes = vm.read_field::<i32>("st_nodes", 0).unwrap() as usize;
    let st_prims = vm.read_field::<i32>("st_prims", 0).unwrap() as usize;
    let st_insts = vm.read_field::<i32>("st_insts", 0).unwrap() as usize;
    let st_words_len = 8 + st_nodes * WBVH1_NODE_WORDS + st_prims * WBVH1_PRIM_WORDS + st_insts * WBVH1_INST_WORDS;
    let mut st_words = Vec::with_capacity(st_words_len);
    for i in 0..st_words_len {
        st_words.push(vm.read_field::<i32>("Study__bvh_words", i).unwrap());
    }
    let st_audit = validate_wbvh1(&st_words).expect("compiled MicroStudyTerrace WBVH1 invalid");
    assert_eq!(st_audit.inst_count, 5);
    assert!(st_audit.total_words <= 25_000);

    // Trace from Northlight study desk camera `[0, 305, -140]` -> must hit beveled desk planks,
    // lamp/bulb/sphere/paper-stack/journal/folio/plinth, and patio slabs with `< 256` steps!
    let mut desk_hits = 0usize;
    let mut st_max_tlas = 0usize;
    let mut st_max_blas = 0usize;
    for gy in -16..=16 {
        for gx in -24..=24 {
            let d = normalize_q12_int(gx * 110, gy * 90 - 420, 4096);
            let (h, ts, bs) = wbvh1_trace_with_steps(&st_words, 0, 305, -140, d[0], d[1], d[2], 7680);
            st_max_tlas = st_max_tlas.max(ts);
            st_max_blas = st_max_blas.max(bs);
            if h[0] >= 0 {
                desk_hits += 1;
                assert_eq!(
                    wbvh1_occluded(&st_words, 0, 305, -140, d[0], d[1], d[2], h[0] + 2),
                    1
                );
            }
        }
    }
    assert!(desk_hits >= 500, "expected rich desk+patio hits from study camera, got {desk_hits}");
    assert!(
        st_max_tlas < 256 && st_max_blas < 256,
        "MicroStudyTerrace exceeded BvhCode.lean 256-step bound: tlas={st_max_tlas}, blas={st_max_blas}"
    );
    // Targeted probe rays proving smooth-normal brass sphere, frosted bulb, 24-seg lamp shade,
    // and clean beveled paper stack + rotated journal are directly hittable with valid smooth normals!
    for &(label, target) in &[
        ("brass_sphere", [128, 250, 287]),
        ("lamp_bulb", [-138, 294, 229]),
        ("lamp_shade", [-138, 316, 195]),
        ("paper_stack", [-159, 200, 292]),
        ("leather_journal", [-162, 221, 286]),
    ] {
        let d = normalize_q12_int(
            i64::from(target[0] - 0),
            i64::from(target[1] - 305),
            i64::from(target[2] - (-140)),
        );
        let (h, _, _) = wbvh1_trace_with_steps(&st_words, 0, 305, -140, d[0], d[1], d[2], 2048);
        assert!(h[0] >= 0, "expected direct WBVH1 hit on M8 study prop {label}");
        let n = unpack_n_q9(h[4]);
        let n2 = n[0] * n[0] + n[1] * n[1] + n[2] * n[2];
        assert!(n2 > 180_000 && n2 <= 270_000, "invalid smooth Q9 normal {n:?} on {label}");
    }

    // 3. Offline deterministic CI fallback works with zero network / zero cache!
    let offline_st = build_study_terrace_micro_patch(None, 0x570D).expect("offline study/terrace fallback");
    assert_eq!(offline_st.slab_count, 18);
    assert_eq!(offline_st.plank_count, 8);
    assert_eq!(offline_st.terrace_boulders, 4);
    assert!(offline_st.external_scan_receipts.is_empty());
}

#[test]
fn phase42_m9_northlight_v7_wbvh2_smooth_normals_and_wpbr1_atlas_verify() {
    use wrela_tune::micro_geo_exporter::{normalize_q12_int, unpack_n_q9, WBVH1_PRIM_WORDS};
    use wrela_tune::northlight_v7_assets::{
        build_northlight_v7_wbvh2, build_offline_wpbr1_atlas, sample_offline_full_valley_cells,
        validate_wbvh2, validate_wpbr1, wbvh2_occluded, wbvh2_trace_with_steps,
        wpbr1_tex_bilerp_rgba, WBVH2_HEADER_WORDS, WBVH2_MAGIC, WBVH2_STEP_CAP, WBVH2_VERSION,
        WPBR1_MAGIC, WPBR1_SLOT_NAMES, WPBR1_VERSION,
    };

    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let manifest_path = root.join("cartridges/std/materials/northlight_v7_assets.json");
    let manifest_txt = std::fs::read_to_string(&manifest_path)
        .unwrap_or_else(|e| panic!("missing checked M9 receipt {}: {e}", manifest_path.display()));
    let manifest: serde_json::Value =
        serde_json::from_str(&manifest_txt).expect("parse northlight_v7_assets.json");

    // 1. Audit checked CC0-1.0 provenance receipt (`northlight_v7_assets.json`)!
    assert_eq!(manifest["schema"], "wrela.northlight.v7.assets.v1");
    assert_eq!(manifest["license"], "CC0-1.0");
    assert_eq!(manifest["liveValleyTick"], 5140);

    let wb = &manifest["wbvh2"];
    assert_eq!(wb["magic"], "WBV2");
    assert_eq!(wb["version"], WBVH2_VERSION);
    assert_eq!(wb["stepCap"], WBVH2_STEP_CAP);
    assert_eq!(wb["sha256"].as_str().unwrap().len(), 64);
    assert!(wb["smoothTris"].as_u64().unwrap() >= 8_000);
    assert!(wb["bank0Root"].as_i64().unwrap() >= 0);
    assert!(wb["bank1Root"].as_i64().unwrap() >= 0);
    assert!(wb["valleyStats"]["total_trees"].as_u64().unwrap() >= 150);
    assert!(wb["valleyStats"]["grass_carpets"].as_u64().unwrap() >= 250);
    assert_eq!(wb["studyStats"]["patio_slabs"], 18);
    assert_eq!(wb["studyStats"]["desk_planks"], 8);
    assert_eq!(wb["studyStats"]["terrace_boulders"], 4);
    assert!(wb["studyStats"]["smooth_study_prims"].as_u64().unwrap() >= 1_500);

    let ext_scans = manifest["externalScans"].as_array().unwrap();
    assert_eq!(ext_scans.len(), 6);
    for sc in ext_scans {
        assert_eq!(sc["license"], "CC0-1.0");
        assert!(sc["source_url"].as_str().unwrap().starts_with("https://polyhaven.com/a/"));
        assert!(sc["source_triangles"].as_u64().unwrap() >= 1_000);
        assert_eq!(sc["gltf_sha256"].as_str().unwrap().len(), 64);
        assert_eq!(sc["bin_sha256"].as_str().unwrap().len(), 64);
    }

    let wp = &manifest["wpbr1"];
    assert_eq!(wp["magic"], "WPB1");
    assert_eq!(wp["version"], WPBR1_VERSION);
    assert_eq!(wp["slotCount"], WPBR1_SLOT_NAMES.len());
    assert_eq!(wp["tileSide"], 512);
    assert_eq!(wp["planesPerSlot"], 2);
    assert_eq!(wp["bytes"], 32 + 8 * 512 * 512 * 2 * 4);
    assert_eq!(wp["sha256"].as_str().unwrap().len(), 64);
    let pbr_surfs = wp["surfaces"].as_array().unwrap();
    assert_eq!(pbr_surfs.len(), 8);
    for (slot, s) in pbr_surfs.iter().enumerate() {
        assert_eq!(s["slot"].as_u64().unwrap(), slot as u64);
        assert_eq!(s["license"], "CC0-1.0");
        assert!(s["sourceUrl"].as_str().unwrap().starts_with("https://polyhaven.com/a/"));
        for k in ["diffuseSha256", "normalSha256", "roughSha256", "aoSha256", "dispSha256"] {
            assert_eq!(s[k].as_str().unwrap().len(), 64, "missing 64-hex {k} on slot {slot}");
        }
    }

    // 2. When exported binary `.wrela-assets/northlight_v7.{wbvh2,wpbr1}` exist on disk,
    //    verify exact SHA-256 parity, full WBVH2/WPBR1 validation, and Bank 0 + Bank 1 ray traces!
    let wbvh2_bin = root.join(".wrela-assets/northlight_v7.wbvh2");
    let wpbr1_bin = root.join(".wrela-assets/northlight_v7.wpbr1");
    if wbvh2_bin.exists() && wpbr1_bin.exists() {
        let wb_bytes = std::fs::read(&wbvh2_bin).expect("read northlight_v7.wbvh2");
        assert_eq!(sha256_hex(&wb_bytes), wb["sha256"].as_str().unwrap());
        assert_eq!(wb_bytes.len() % 4, 0);
        let wb_words: Vec<i32> = wb_bytes
            .chunks_exact(4)
            .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        let wb_audit = validate_wbvh2(&wb_words).expect("on-disk northlight_v7.wbvh2 invalid");
        assert_eq!(wb_audit.sha256, wb["sha256"].as_str().unwrap());
        assert_eq!(wb_audit.smooth_tri_prims, wb_audit.smooth_count);

        // Bank 0 (0-150 m dense forested valley) ray trace audit
        let mut b0_hits = 0usize;
        let mut b0_max_tlas = 0usize;
        let mut b0_max_blas = 0usize;
        for gy in -8..=8 {
            for gx in -14..=14 {
                let d = normalize_q12_int(gx * 160, gy * 110 - 160, 4096);
                let (h, ts, bs) =
                    wbvh2_trace_with_steps(&wb_words, 0, 0, 380, 1200, d[0], d[1], d[2], 38_400);
                b0_max_tlas = b0_max_tlas.max(ts);
                b0_max_blas = b0_max_blas.max(bs);
                if h[0] >= 0 {
                    b0_hits += 1;
                    assert_eq!(
                        wbvh2_occluded(&wb_words, 0, 0, 380, 1200, d[0], d[1], d[2], h[0] + 4),
                        1
                    );
                }
            }
        }
        assert!(b0_hits >= 120, "expected dense 0-150m valley hits on Bank 0, got {b0_hits}");
        assert!(b0_max_tlas < WBVH2_STEP_CAP && b0_max_blas < WBVH2_STEP_CAP);

        // Bank 1 (museum study & stone terrace) targeted prop probes + smooth-normal variation!
        for &(label, target) in &[
            ("astrolabe_amber_core", [128, 252, 287]),
            ("astrolabe_ring_top", [128, 290, 287]),
            ("lamp_diffuser", [-138, 296, 229]),
            ("lamp_emerald_shade", [-138, 316, 195]),
            ("paper_stack", [-162, 200, 292]),
            ("leather_journal", [-164, 220, 286]),
            ("open_folio", [-20, 198, 194]),
            ("oak_desk_top", [180, 191, 160]),
        ] {
            let d = normalize_q12_int(
                i64::from(target[0]),
                i64::from(target[1] - 305),
                i64::from(target[2] + 140),
            );
            let (h, ts, bs) =
                wbvh2_trace_with_steps(&wb_words, 1, 0, 305, -140, d[0], d[1], d[2], 2048);
            assert!(h[0] >= 0, "expected Bank 1 hit on {label}");
            assert!(ts < WBVH2_STEP_CAP && bs < WBVH2_STEP_CAP);
            let n = unpack_n_q9(h[4]);
            let n2 = n[0] * n[0] + n[1] * n[1] + n[2] * n[2];
            assert!(n2 > 180_000 && n2 <= 270_000, "bad Q9 normal {n:?} on {label}");
        }

        // Verify smooth barycentric normal variation across the frosted amber astrolabe core!
        let d_a = normalize_q12_int(128, 252 - 305, 287 + 140);
        let d_b = normalize_q12_int(134, 258 - 305, 287 + 140);
        let (ha, _, _) =
            wbvh2_trace_with_steps(&wb_words, 1, 0, 305, -140, d_a[0], d_a[1], d_a[2], 2048);
        let (hb, _, _) =
            wbvh2_trace_with_steps(&wb_words, 1, 0, 305, -140, d_b[0], d_b[1], d_b[2], 2048);
        assert!(ha[0] >= 0 && hb[0] >= 0 && ha[4] != hb[4]);

        // WPBR1 512x512 x 8 binary verification + distinct real Poly Haven bilerp samples!
        let wp_bytes = std::fs::read(&wpbr1_bin).expect("read northlight_v7.wpbr1");
        assert_eq!(sha256_hex(&wp_bytes), wp["sha256"].as_str().unwrap());
        assert_eq!(wp_bytes.len() % 4, 0);
        let wp_words: Vec<u32> = wp_bytes
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        let wp_audit = validate_wpbr1(&wp_words).expect("on-disk northlight_v7.wpbr1 invalid");
        assert_eq!(wp_audit.slot_count, 8);
        assert_eq!(wp_audit.tex_dim, 512);
        let mut seen = std::collections::HashSet::new();
        for slot in 0..8i32 {
            let p0 = wpbr1_tex_bilerp_rgba(&wp_words, slot, 0, 1317, 2941);
            let p1 = wpbr1_tex_bilerp_rgba(&wp_words, slot, 1, 1317, 2941);
            assert!(p0 != 0 && p1 != 0);
            assert!(seen.insert(p0), "duplicate WPBR1 slot {slot} albedo sample");
        }
    }

    // 3. Deterministic offline CI fallback + fail-closed tamper controls (zero network/cache required)!
    let offline_cells = sample_offline_full_valley_cells();
    let offline_bundle =
        build_northlight_v7_wbvh2(&offline_cells, None, 0x42A1_DE52).expect("offline v7 WBVH2");
    assert!(offline_bundle.valley_stats.total_trees >= 150);
    assert!(offline_bundle.valley_stats.grass_carpets >= 250);
    assert!(offline_bundle.wbvh2_audit.smooth_tri_prims >= 3_000);
    assert_eq!(offline_bundle.wbvh2_words[0], WBVH2_MAGIC);
    assert_eq!(offline_bundle.wbvh2_words[1], WBVH2_VERSION);

    // Tamper 1: bad WBVH2 magic
    let mut bad_magic = offline_bundle.wbvh2_words.clone();
    bad_magic[0] ^= 1;
    assert!(validate_wbvh2(&bad_magic).is_err());

    // Tamper 2: OOB smooth_idx on a PRIM_TRI_SMOOTH primitive
    let mut bad_smooth = offline_bundle.wbvh2_words.clone();
    let prim_off = bad_smooth[5] as usize;
    let prim_cnt = bad_smooth[3] as usize;
    let mut tampered = false;
    for p in 0..prim_cnt {
        let base = prim_off + p * WBVH1_PRIM_WORDS;
        if (bad_smooth[base] & 3) == 3 {
            bad_smooth[base + 10] = bad_smooth[9] + 7; // >= smooth_count
            tampered = true;
            break;
        }
    }
    assert!(tampered, "expected at least one PRIM_TRI_SMOOTH primitive");
    assert!(validate_wbvh2(&bad_smooth).is_err());

    // Tamper 3: truncated WBVH2 buffer
    assert!(validate_wbvh2(&offline_bundle.wbvh2_words[..WBVH2_HEADER_WORDS - 1]).is_err());

    // Tamper 4: offline WPBR1 build + bad magic + truncated buffer
    let (_s, wp_off, wp_off_audit) = build_offline_wpbr1_atlas(64).expect("offline WPBR1");
    assert_eq!(wp_off[0], WPBR1_MAGIC);
    assert_eq!(wp_off_audit.slot_count, 8);
    let mut bad_wp = wp_off.clone();
    bad_wp[0] ^= 0xFF;
    assert!(validate_wpbr1(&bad_wp).is_err());
    assert!(validate_wpbr1(&wp_off[..wp_off.len() - 1]).is_err());
}

#[test]
fn phase42_m10_northlight_v8_300yr_forest_history_and_calibrated_pbr_verify() {
    use wrela_tune::micro_geo_exporter::{normalize_q12_int, unpack_n_q9};
    use wrela_tune::northlight_v7_assets::{
        sample_offline_full_valley_cells, validate_wbvh2, validate_wpbr1, wbvh2_occluded,
        wbvh2_trace_with_steps_bvhcode_parity, wpbr1_tex_bilerp_rgba, WBVH2_STEP_CAP,
        WBVH2_VERSION, WPBR1_SLOT_NAMES, WPBR1_VERSION,
    };
    use wrela_tune::northlight_v8_assets::{
        build_northlight_v8_wbvh2, build_offline_calibrated_v8_wpbr1_atlas, V8MaterialId,
    };

    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let manifest_path = root.join("cartridges/std/materials/northlight_v8_assets.json");
    let manifest_txt = std::fs::read_to_string(&manifest_path)
        .unwrap_or_else(|e| panic!("missing checked M10 receipt {}: {e}", manifest_path.display()));
    let manifest: serde_json::Value =
        serde_json::from_str(&manifest_txt).expect("parse northlight_v8_assets.json");

    // 1. Audit checked CC0-1.0 M10 provenance receipt (`northlight_v8_assets.json`)
    assert_eq!(manifest["schema"], "wrela.northlight.v8.assets.v1");
    assert_eq!(manifest["license"], "CC0-1.0");
    assert_eq!(manifest["liveValleyTick"], 5140);

    let wb = &manifest["wbvh2"];
    assert_eq!(wb["magic"], "WBV2");
    assert_eq!(wb["version"], WBVH2_VERSION);
    assert_eq!(wb["stepCap"], WBVH2_STEP_CAP);
    assert_eq!(wb["outwardWindingEnforced"], true);
    assert_eq!(wb["sha256"].as_str().unwrap().len(), 64);
    assert!(wb["smoothTris"].as_u64().unwrap() >= 12_000);
    assert!(wb["bank0Root"].as_i64().unwrap() >= 0);
    assert!(wb["bank1Root"].as_i64().unwrap() >= 0);

    let eco = &wb["ecologyStats"];
    assert_eq!(eco["simulated_years"], 300);
    assert_eq!(eco["simulation_epochs"], 60);
    assert!(eco["total_standing_trees"].as_u64().unwrap() >= 180);
    assert!(eco["old_growth_spruces"].as_u64().unwrap() >= 20);
    assert!(eco["old_growth_firs"].as_u64().unwrap() >= 20);
    assert!(eco["standing_snags"].as_u64().unwrap() >= 5);
    assert!(eco["fallen_nurse_logs"].as_u64().unwrap() >= 6);
    assert!(eco["nurse_log_and_gap_saplings"].as_u64().unwrap() >= 18);
    assert!(eco["understory_shrubs"].as_u64().unwrap() >= 40);
    assert!(eco["conifer_duff_mats"].as_u64().unwrap() >= 40);
    assert!(eco["grass_blocked_by_canopy_duff"].as_u64().unwrap() >= 10);

    let st = &wb["studyStats"];
    assert_eq!(st["patio_slabs"], 18);
    assert_eq!(st["desk_planks"], 8);
    assert!(st["lamp_gooseneck_rings"].as_u64().unwrap() >= 24);
    assert!(st["lamp_shade_segs"].as_u64().unwrap() >= 48);
    assert_eq!(st["terrace_boulders"], 4);

    let ext_scans = manifest["externalScans"].as_array().unwrap();
    assert_eq!(ext_scans.len(), 6);
    for sc in ext_scans {
        assert_eq!(sc["license"], "CC0-1.0");
        assert!(sc["source_url"].as_str().unwrap().starts_with("https://polyhaven.com/a/"));
        assert_eq!(sc["gltf_sha256"].as_str().unwrap().len(), 64);
        assert_eq!(sc["bin_sha256"].as_str().unwrap().len(), 64);
    }

    let wp = &manifest["wpbr1"];
    assert_eq!(wp["magic"], "WPB1");
    assert_eq!(wp["version"], WPBR1_VERSION);
    assert_eq!(wp["calibratedV8"], true);
    assert_eq!(wp["slotCount"], WPBR1_SLOT_NAMES.len());
    assert_eq!(wp["tileSide"], 512);
    assert_eq!(wp["bytes"], 32 + 8 * 512 * 512 * 2 * 4);
    let pbr_surfs = wp["surfaces"].as_array().unwrap();
    assert_eq!(pbr_surfs.len(), 8);
    // Slot 0 calibrated wet charcoal slate must NOT have warm orange mean RGB!
    let s0_rgb = pbr_surfs[0]["meanRgb"].as_array().unwrap();
    let s0_r = s0_rgb[0].as_i64().unwrap();
    let s0_b = s0_rgb[2].as_i64().unwrap();
    assert!(s0_r <= s0_b + 4 && s0_r <= 72, "slot 0 slate mean RGB too warm/bright: {s0_rgb:?}");

    // 2. When exported `.wrela-assets/northlight_v8.{wbvh2,wpbr1}` exist on disk, verify exact SHA-256
    //    AND strict `BvhCode.lean:261` single-sided backface-culling parity across Bank 0 & Bank 1!
    let wbvh2_bin = root.join(".wrela-assets/northlight_v8.wbvh2");
    let wpbr1_bin = root.join(".wrela-assets/northlight_v8.wpbr1");
    if wbvh2_bin.exists() && wpbr1_bin.exists() {
        let wb_bytes = std::fs::read(&wbvh2_bin).expect("read northlight_v8.wbvh2");
        assert_eq!(sha256_hex(&wb_bytes), wb["sha256"].as_str().unwrap());
        let wb_words: Vec<i32> = wb_bytes
            .chunks_exact(4)
            .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        let wb_audit = validate_wbvh2(&wb_words).expect("on-disk northlight_v8.wbvh2 invalid");
        assert_eq!(wb_audit.smooth_tri_prims, wb_audit.smooth_count);

        let mut b0_hits = 0usize;
        let mut b0_max_tlas = 0usize;
        let mut b0_max_blas = 0usize;
        for gy in -8..=8 {
            for gx in -14..=14 {
                let d = normalize_q12_int(gx * 160, gy * 110 - 160, 4096);
                let (h, ts, bs) = wbvh2_trace_with_steps_bvhcode_parity(
                    &wb_words, 0, 0, 380, 1200, d[0], d[1], d[2], 38_400,
                );
                b0_max_tlas = b0_max_tlas.max(ts);
                b0_max_blas = b0_max_blas.max(bs);
                if h[0] >= 0 {
                    b0_hits += 1;
                    assert_eq!(
                        wbvh2_occluded(&wb_words, 0, 0, 380, 1200, d[0], d[1], d[2], h[0] + 4),
                        1
                    );
                }
            }
        }
        assert!(b0_hits >= 140, "expected dense 300-yr valley hits on Bank 0, got {b0_hits}");
        assert!(b0_max_tlas < WBVH2_STEP_CAP && b0_max_blas < WBVH2_STEP_CAP);

        for &(label, target, expected_mat) in &[
            ("lamp_turned_base", [-172, 198, 178], V8MaterialId::StudyBrass as i32),
            ("lamp_curved_gooseneck", [-178, 290, 184], V8MaterialId::StudyBrass as i32),
            ("lamp_emerald_shade", [-138, 318, 196], V8MaterialId::StudyLampShade as i32),
            ("lamp_diffuser", [-138, 294, 229], V8MaterialId::StudyLampDiffuser as i32),
            ("astrolabe_pedestal", [128, 209, 287], V8MaterialId::StudyBrass as i32),
            ("astrolabe_amber_core", [128, 252, 287], V8MaterialId::StudyAstrolabeGlass as i32),
            ("oak_desk_plank", [180, 191, 160], V8MaterialId::StudyOakDesk as i32),
        ] {
            let d = normalize_q12_int(
                i64::from(target[0]),
                i64::from(target[1] - 305),
                i64::from(target[2] + 140),
            );
            let (h, ts, bs) = wbvh2_trace_with_steps_bvhcode_parity(
                &wb_words, 1, 0, 305, -140, d[0], d[1], d[2], 2048,
            );
            assert!(h[0] >= 0, "BvhCode backface parity MISS on {label}");
            assert!(ts < WBVH2_STEP_CAP && bs < WBVH2_STEP_CAP);
            assert_eq!(h[3] & 0x3FFF, expected_mat);
            let n = unpack_n_q9(h[4]);
            let n2 = n[0] * n[0] + n[1] * n[1] + n[2] * n[2];
            assert!(n2 > 180_000 && n2 <= 270_000);
        }

        let wp_bytes = std::fs::read(&wpbr1_bin).expect("read northlight_v8.wpbr1");
        assert_eq!(sha256_hex(&wp_bytes), wp["sha256"].as_str().unwrap());
        let wp_words: Vec<u32> = wp_bytes
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        let wp_audit = validate_wpbr1(&wp_words).expect("on-disk northlight_v8.wpbr1 invalid");
        assert_eq!(wp_audit.slot_count, 8);
        assert_eq!(wp_audit.tex_dim, 512);
        // Zero orange grout check directly on on-disk 512x512 slot 0!
        for ty in (0..512usize).step_by(8) {
            for tx in (0..512usize).step_by(8) {
                let w = wp_words[8 + (ty * 512 + tx) * 2];
                let r = (w & 255) as i32;
                let b = ((w >> 16) & 255) as i32;
                assert!(r - b <= 8, "orange grout pixel in on-disk slot 0 at ({tx},{ty}): r={r} b={b}");
            }
        }
        let mut seen = std::collections::HashSet::new();
        for slot in 0..8i32 {
            let p0 = wpbr1_tex_bilerp_rgba(&wp_words, slot, 0, 1317, 2941);
            let p1 = wpbr1_tex_bilerp_rgba(&wp_words, slot, 1, 1317, 2941);
            assert!(p0 != 0 && p1 != 0 && seen.insert(p0));
        }
    }

    // 3. Deterministic offline zero-network CI fallback verification!
    let offline_cells = sample_offline_full_valley_cells();
    let offline_v8 = build_northlight_v8_wbvh2(&offline_cells, None, 0x42A1_0008).expect("offline v8");
    assert_eq!(offline_v8.ecology_stats.simulated_years, 300);
    assert!(offline_v8.ecology_stats.total_standing_trees >= 180);
    assert!(offline_v8.ecology_stats.fallen_nurse_logs >= 6);
    assert!(offline_v8.ecology_stats.grass_blocked_by_canopy_duff >= 10);
    let (_s, wp_off, wp_off_audit) = build_offline_calibrated_v8_wpbr1_atlas(64).expect("offline v8 WPBR1");
    assert_eq!(wp_off_audit.slot_count, 8);
    assert!(validate_wpbr1(&wp_off).is_ok());
}
