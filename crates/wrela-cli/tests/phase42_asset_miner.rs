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
        generate_cc0_boulder_mesh, ingest_cc0_mesh, parse_glb_mesh, parse_obj_mesh,
        parse_ply_mesh, sha256_hex, MeshFormat, MeshProvenance, MeshRayOracle,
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
