//! Wave 2B `@foundation` M13 — Mechanism #3: Law-Conditioned `100B -> 1T` `K-HyperNet`
//! On-the-Fly Workgroup-SRAM Expert Generator + Benna-Fusi Sparse CoW Counterexample Overlay
//! + Controlled Equal-Bytes & Equal-Active-Compute A/B Showdown.
//!
//! STRICT INVARIANTS:
//! - ZERO floating-point arithmetic (`i8`/`i16`/`i32`/`i64`/`u32`/`u64` only).
//! - ZERO hardcoded chess legality engine inside any learner (ground-truth environment feedback
//!   lives strictly in the test harness; learners see only raw 64-square board + move geometry +
//!   `WaveScroll` rulebook tokens).
//! - Official ARC-AGI-3 strictly sealed & excluded.
//! - Strict Shannon / R2 honesty (`WRELA_FRONTIER_RESOURCE_MODEL.md:61,257-269`): all 4 counts
//!   (virtual addressable positions, learned R2 degrees of freedom & stored bytes, peak residency
//!   by tier, and active ops/tick) reported strictly separately, plus honest reporting of wins,
//!   ties, AND Shannon-limit losses on unstructured random data!

use wrela_flash::gutenberg_pack::{starter_curriculum_corpus, verify_curriculum_entry_safety};
use wrela_gpu::{
    expand_2e8_block_cpu, multi_agent_cow_accounting, squared_error_u64, validate_wgsl_zero_float,
    BennaFusiCowOverlay, GpuContext, KHyperNetConfig, KHyperNetGpuEngine, KHyperNetScale,
    KHyperNetState, LawConditionedKey, K_HYPERNET_MATVEC_WGSL, K_HYPERNET_WORKGROUP_SRAM_BYTES,
    K_HYPERNET_WORKGROUP_SRAM_CAP_BYTES,
};
use wrela_host::real_mind::backbone::{DetRng, GRID_CELLS};
use wrela_host::real_mind::literacy_chess::{MorphemePredLang, PhysicalChessFeedback};

fn det_input_vec(len: usize, seed: u64, mag: i32) -> Vec<i32> {
    let mut rng = DetRng::new(seed);
    let span = (2 * mag + 1).max(1) as u64;
    (0..len)
        .map(|_| ((rng.next_u64() % span) as i32) - mag)
        .collect()
}

fn det_ctx(seed: u64) -> [i8; 8] {
    let mut rng = DetRng::new(seed);
    let mut out = [0i8; 8];
    for slot in &mut out {
        *slot = (((rng.next_u64() % 193) as i32) - 96) as i8;
    }
    out
}

/// Pure-integer `2*E8` D8 parity check: every coordinate even in `[-126, 126]` and `sum % 4 == 0`.
fn assert_valid_2e8_block(w: &[i32; 8]) {
    let mut sum = 0i32;
    for &c in w {
        assert!(
            (-126..=126).contains(&c) && (c & 1) == 0,
            "coordinate {c} violates 2*E8 even lattice bound [-126, 126]"
        );
        sum += c;
    }
    assert_eq!(
        sum & 3,
        0,
        "2*E8 block sum {sum} not divisible by 4: {w:?}"
    );
}

// ============================================================================
// TEST 1: `100B` & `1T` GPU Workgroup-SRAM `0-LSB` Parity + R2/R3/R4 Receipt
// ============================================================================

#[test]
fn phase45_k_hypernet_100b_and_1t_gpu_zero_lsb_and_r2_receipt() {
    let audit = validate_wgsl_zero_float(K_HYPERNET_MATVEC_WGSL)
        .expect("K_HYPERNET_MATVEC_WGSL must pass naga zero-float & uniformity audit");
    assert!(audit.zero_float_certified);
    assert!(
        K_HYPERNET_WORKGROUP_SRAM_BYTES <= K_HYPERNET_WORKGROUP_SRAM_CAP_BYTES,
        "workgroup SRAM {} B must be <= {} B",
        K_HYPERNET_WORKGROUP_SRAM_BYTES,
        K_HYPERNET_WORKGROUP_SRAM_CAP_BYTES
    );

    for (scale, min_virtual, min_active_ops) in [
        (
            KHyperNetScale::Scale100B,
            100_000_000_000u64,
            30_000_000u64,
        ),
        (
            KHyperNetScale::Scale1T,
            1_000_000_000_000u64,
            60_000_000u64,
        ),
    ] {
        let cfg = KHyperNetConfig::for_scale(scale);
        let mut state = KHyperNetState::new(cfg.clone(), 0x100B_0001).expect("state init");

        // Verify exact 2*E8 lattice membership across sampled blocks.
        let sample_u_mod = [312, -488, 177, -95, 621, -740, 88, 405];
        for cb in 0..16 {
            let blk = expand_2e8_block_cpu(&sample_u_mod, &state.layer_cores[0], cfg.col_lo_len, cb);
            assert_valid_2e8_block(&blk);
        }

        // Inject a small sparse Benna-Fusi CoW overlay on one virtual key to test GPU overlay path too!
        let key_main = LawConditionedKey::new(0, 7, 3, det_ctx(0xABCD_0001));
        let x_ext = {
            let mut v = det_input_vec(cfg.in_dim(), 0x5555_0001, 24_000);
            // Include extremal i16 corners to stress 64-bit overflow-free arithmetic!
            v[0] = i16::MIN as i32;
            v[1] = i16::MAX as i32;
            v[cfg.in_dim() - 1] = i16::MIN as i32;
            v
        };
        let target_patch = det_input_vec(cfg.out_dim(), 0x7777_0001, 1024);
        let (_lb, _la, written) = state.apply_awake_counterexample_cow(key_main, &x_ext, &target_patch, 4);
        assert!(written > 0, "CoW overlay must write sparse entries");

        let receipt = state.resource_receipt();
        // STRICT SHANNON / R2 HONESTY ASSERTIONS:
        assert!(
            receipt.virtual_addressable_positions >= min_virtual,
            "{}: virtual positions {} < {}",
            receipt.scale_label,
            receipt.virtual_addressable_positions,
            min_virtual
        );
        assert!(
            receipt.learned_r2_degrees_of_freedom < receipt.virtual_addressable_positions / 10_000,
            "learned R2 DoF ({}) must be strictly separated from virtual positions ({})",
            receipt.learned_r2_degrees_of_freedom,
            receipt.virtual_addressable_positions
        );
        assert!(receipt.r3_sram_within_16kib);
        assert!(receipt.r4_vram_within_300mib);
        assert!(receipt.active_ops_per_tick >= min_active_ops);

        // Live GPU dispatch & 0-LSB parity against CPU reference (both with overlay & clean keys)!
        let ctx = GpuContext::acquire().expect("Apple M4 Metal / Vulkan GPU required");
        let gpu = KHyperNetGpuEngine::new(ctx, &state).expect("KHyperNetGpuEngine init");

        // 1. Key WITH sparse Benna-Fusi CoW overlay:
        let ov_gpu = state.overlay.packed_gpu_entries_for_key(&key_main);
        let cpu_ov = state.matvec_cpu_ref(key_main, &x_ext);
        let (gpu_ov, disp_ov) = gpu
            .dispatch_matvec(key_main, &x_ext, &ov_gpu)
            .expect("GPU dispatch with overlay");
        assert_eq!(
            gpu_ov, cpu_ov,
            "{}: GPU != CPU (0-LSB violation with Benna-Fusi overlay!)",
            receipt.scale_label
        );

        // 2. Discrimination negative control: 4 distinct virtual keys across (law, regime, context)
        //    must produce 4 distinct outputs AND each match CPU bit-for-bit!
        let probe_keys = [
            LawConditionedKey::new(0, 7, 0, det_ctx(0x1111)),
            LawConditionedKey::new(0, 7, 5, det_ctx(0x1111)),
            LawConditionedKey::new(0, 7, 5, det_ctx(0x2222)),
            LawConditionedKey::new(0, 42, 0, det_ctx(0x1111)),
        ];
        let mut hashes = Vec::new();
        for &pk in &probe_keys {
            let cpu_y = state.matvec_cpu_ref(pk, &x_ext);
            let (gpu_y, disp) = gpu
                .dispatch_matvec(pk, &x_ext, &[])
                .expect("GPU dispatch clean");
            assert_eq!(gpu_y, cpu_y, "{}: 0-LSB mismatch on {pk:?}", receipt.scale_label);
            hashes.push(disp.output_hash);
        }
        hashes.sort_unstable();
        hashes.dedup();
        assert_eq!(
            hashes.len(),
            probe_keys.len(),
            "{}: distinct virtual keys must expand to distinct non-aliased experts!",
            receipt.scale_label
        );

        println!(
            "[phase45_m13 {} on {} ({})] 0-LSB PASS | dispatch={}us | SRAM={}B (<=16KiB)\n  \
             (1) virtual_addressable_positions={} ({} virtual experts)\n  \
             (2) learned_r2_dof={} | stored_bytes={} (seeds={}B, tt={}B, cow={}B, meta={}B) | shannon_ub={} bits\n  \
             (3) residency: host={}B, device_vram={}B (R4<=300MiB={}), shared_immut={}B, private_cow={}B\n  \
             (4) active_positions/decision={} | active_ops/tick={}",
            receipt.scale_label,
            disp_ov.adapter,
            disp_ov.backend,
            disp_ov.elapsed_us,
            receipt.workgroup_sram_bytes,
            receipt.virtual_addressable_positions,
            receipt.total_virtual_experts,
            receipt.learned_r2_degrees_of_freedom,
            receipt.total_stored_bytes,
            receipt.seed_bytes,
            receipt.tt_core_bytes,
            receipt.overlay_cow_bytes,
            receipt.routing_meta_bytes,
            receipt.shannon_capacity_bits_upper_bound,
            receipt.host_resident_bytes,
            receipt.device_vram_bytes,
            receipt.r4_vram_within_300mib,
            receipt.shared_immutable_bytes,
            receipt.private_cow_overlay_bytes,
            receipt.active_positions_per_decision,
            receipt.active_ops_per_tick,
        );
    }
}

// ============================================================================
// TEST 2: Benna-Fusi CoW Awake `O(1)` Patch + Sleep `ParAD` Global Sibling Repair
//         vs. Matched Non-Refactored Overlay-Only Control
// ============================================================================

#[test]
fn phase45_k_hypernet_benna_fusi_cow_and_sleep_global_sibling_repair() {
    let cfg = KHyperNetConfig {
        label: "sibling-repair-128x128".into(),
        num_layers: 2,
        num_laws: 16,
        num_regimes: 8,
        num_semantic_slots: 8,
        row_hi_len: 16,
        row_lo_len: 8,
        col_hi_len: 16,
        col_lo_len: 8,
        top_k_active: 2,
        out_shift: 7,
    };

    let key_trigger = LawConditionedKey::new(0, 3, 0, det_ctx(0x1001));
    let sibling_keys: Vec<LawConditionedKey> = (0..16u64)
        .map(|i| LawConditionedKey::new(0, 3, (1 + (i % 7)) as u32, det_ctx(0x2000 + i * 37)))
        .collect();
    let unrelated_keys: Vec<LawConditionedKey> = (0..16u64)
        .map(|i| LawConditionedKey::new(0, 7, (i % 8) as u32, det_ctx(0x3000 + i * 53)))
        .collect();
    let sib_xs: Vec<Vec<i32>> = (0..16u64)
        .map(|i| det_input_vec(cfg.in_dim(), 0x5000 + i * 131, 512))
        .collect();

    // ------------------------------------------------------------------------
    // PART 2A: STRICT SINGLE-COUNTEREXAMPLE (1 observation on 1 virtual expert)
    //          GLOBAL SIBLING REPAIR vs. MATCHED OVERLAY-ONLY CONTROL
    // ------------------------------------------------------------------------
    let oracle_one = KHyperNetState::new(cfg.clone(), 0xBEEF_0001).unwrap();
    let mut treat_one = oracle_one.clone();
    // Introduce ONE rank-1 physical-law defect on law 3 (wrong sign on law mode m=0 across all k=0..8):
    // a single counterexample on `key_trigger` should diagnose & repair this law mode across ALL 16 siblings!
    for k in 0..8 {
        let idx = k * 8;
        treat_one.law_seeds[3].g_law[idx] = -treat_one.law_seeds[3].g_law[idx];
        treat_one.law_seeds[3].master_g_law[idx] = (treat_one.law_seeds[3].g_law[idx] as i32) << 4;
    }
    let mut ctrl_one = treat_one.clone();

    // Probe input aligned with mode 0 (so the single counterexample excites the defective physical mode!)
    let mut one_x = vec![0i32; cfg.in_dim()];
    let col_lo_len = cfg.col_lo_len;
    for col in 0..cfg.in_dim() {
        let c_hi = col / col_lo_len;
        let c_lo = col - c_hi * col_lo_len;
        let ch = oracle_one.layer_cores[0].col_core_hi[c_hi * 8] as i32;
        let cl = oracle_one.layer_cores[0].col_core_lo[c_lo * 8] as i32;
        one_x[col] = ((ch * cl) >> 7) * 6;
    }
    let one_y = oracle_one.matvec_cpu_ref(key_trigger, &one_x);
    let sib_one_targets: Vec<Vec<i32>> = sibling_keys
        .iter()
        .zip(sib_xs.iter())
        .map(|(&k, x)| oracle_one.matvec_cpu_ref(k, x))
        .collect();
    let sib_one_pre: Vec<Vec<i32>> = sibling_keys
        .iter()
        .zip(sib_xs.iter())
        .map(|(&k, x)| treat_one.matvec_cpu_ref(k, x))
        .collect();
    let sib_one_loss_before: u64 = sib_one_pre
        .iter()
        .zip(sib_one_targets.iter())
        .map(|(p, t)| squared_error_u64(p, t))
        .sum();

    // Awake O(1) CoW patch on LITERALLY ONE counterexample on `key_trigger`:
    let (one_lb, one_la, one_w) =
        treat_one.apply_awake_counterexample_cow(key_trigger, &one_x, &one_y, 12);
    let _ = ctrl_one.apply_awake_counterexample_cow(key_trigger, &one_x, &one_y, 12);
    assert!(one_w > 0 && one_la * 4 < one_lb);
    // Strict non-interference check on all 16 unseen siblings before sleep:
    for (i, (&k, x)) in sibling_keys.iter().zip(sib_xs.iter()).enumerate() {
        assert_eq!(treat_one.matvec_cpu_ref(k, x), sib_one_pre[i]);
    }

    // Sleep ParAD generator refactoring from that SINGLE counterexample:
    let one_ref = treat_one.sleep_refactor_law_generator(3, 96, 1);
    assert!(one_ref.counterexamples_consumed == 1);
    assert!(one_ref.base_loss_after * 4 < one_ref.base_loss_before);
    assert_eq!(treat_one.overlay.active_entry_count(), 0);

    let mut one_treat_sib_loss = 0u64;
    let mut one_ctrl_sib_loss = 0u64;
    let mut one_sib_improved = 0usize;
    for (i, (&k, x)) in sibling_keys.iter().zip(sib_xs.iter()).enumerate() {
        let lt = squared_error_u64(&treat_one.matvec_cpu_ref(k, x), &sib_one_targets[i]);
        let lc = squared_error_u64(&ctrl_one.matvec_cpu_ref(k, x), &sib_one_targets[i]);
        let lp = squared_error_u64(&sib_one_pre[i], &sib_one_targets[i]);
        if lt < lp {
            one_sib_improved += 1;
        }
        one_treat_sib_loss += lt;
        one_ctrl_sib_loss += lc;
    }
    assert_eq!(one_ctrl_sib_loss, sib_one_loss_before);
    assert!(
        one_sib_improved >= 14 && one_treat_sib_loss < sib_one_loss_before,
        "ONE counterexample sleep refactor must repair >=14/16 siblings globally: {one_sib_improved}/16 ({sib_one_loss_before} -> {one_treat_sib_loss})"
    );

    // ------------------------------------------------------------------------
    // PART 2B: FULL 8x8 RANK-8 LAW RECOVERY FROM 8 SPANNING OBSERVATIONS ON ONE
    //          VIRTUAL EXPERT `key_trigger` + LIVE GPU 0-LSB POST-SLEEP PARITY
    // ------------------------------------------------------------------------
    let mut oracle_state = KHyperNetState::new(cfg.clone(), 0xBEEF_1234).unwrap();
    let mut treatment = oracle_state.clone();
    let mut rng_law = DetRng::new(0x0A1C_7777);
    for idx in 0..64 {
        let gv = (((rng_law.next_u64() % 193) as i32) - 96) as i8;
        oracle_state.law_seeds[3].g_law[idx] = gv;
        oracle_state.law_seeds[3].master_g_law[idx] = (gv as i32) << 4;
    }
    let mut control_overlay_only = treatment.clone();

    // 8 observations on ONE virtual expert `key_trigger` (spanning the full rank-8 law subspace!)
    let ce_xs: Vec<Vec<i32>> = (0..8u64)
        .map(|i| det_input_vec(cfg.in_dim(), 0x4000 + i * 97, 512))
        .collect();
    let ce_ys: Vec<Vec<i32>> = ce_xs
        .iter()
        .map(|x| oracle_state.matvec_cpu_ref(key_trigger, x))
        .collect();

    let sib_targets: Vec<Vec<i32>> = sibling_keys
        .iter()
        .zip(sib_xs.iter())
        .map(|(&k, x)| oracle_state.matvec_cpu_ref(k, x))
        .collect();

    let sib_pre_preds: Vec<Vec<i32>> = sibling_keys
        .iter()
        .zip(sib_xs.iter())
        .map(|(&k, x)| treatment.matvec_cpu_ref(k, x))
        .collect();
    let sib_loss_before: u64 = sib_pre_preds
        .iter()
        .zip(sib_targets.iter())
        .map(|(p, t)| squared_error_u64(p, t))
        .sum();
    let other_pre_preds: Vec<Vec<i32>> = unrelated_keys
        .iter()
        .zip(sib_xs.iter())
        .map(|(&k, x)| treatment.matvec_cpu_ref(k, x))
        .collect();

    let (trig_loss_before, trig_loss_after_cow, blocks_w) =
        treatment.apply_awake_counterexample_cow(key_trigger, &ce_xs[0], &ce_ys[0], 12);
    let _ = control_overlay_only.apply_awake_counterexample_cow(key_trigger, &ce_xs[0], &ce_ys[0], 12);
    assert!(blocks_w > 0);
    assert!(
        trig_loss_after_cow * 4 < trig_loss_before,
        "Awake O(1) CoW patch must drop trigger loss >4x immediately: {trig_loss_before} -> {trig_loss_after_cow}"
    );
    for i in 1..ce_xs.len() {
        let _ = treatment.apply_awake_counterexample_cow(key_trigger, &ce_xs[i], &ce_ys[i], 8);
        let _ = control_overlay_only.apply_awake_counterexample_cow(key_trigger, &ce_xs[i], &ce_ys[i], 8);
    }

    // NON-INTERFERENCE CHECK (Awake CoW MUST leave siblings & unrelated laws bit-identical!):
    for (i, (&k, x)) in sibling_keys.iter().zip(sib_xs.iter()).enumerate() {
        assert_eq!(
            treatment.matvec_cpu_ref(k, x),
            sib_pre_preds[i],
            "Awake CoW overlay on trigger MUST NOT interfere with sibling {i}"
        );
    }
    for (i, (&k, x)) in unrelated_keys.iter().zip(sib_xs.iter()).enumerate() {
        assert_eq!(
            treatment.matvec_cpu_ref(k, x),
            other_pre_preds[i],
            "Awake CoW overlay MUST NOT interfere with unrelated law {i}"
        );
    }

    // SLEEP PHASE: Treatment runs Sleep ParAD Generator Refactoring; Matched Control does NOT!
    let cow_bytes_before_sleep = treatment.overlay.stored_bytes();
    assert!(cow_bytes_before_sleep > 0);
    let refactor = treatment.sleep_refactor_law_generator(3, 120, 1);
    assert!(
        refactor.base_loss_after * 4 < refactor.base_loss_before,
        "Sleep ParAD refactoring must collapse base generator loss >4x: {refactor:?}"
    );
    assert!(refactor.overlays_cleared > 0);
    assert_eq!(
        treatment.overlay.active_entry_count(),
        0,
        "Refactored private CoW overlay must be actively forgotten/cleared!"
    );

    // GLOBAL SIBLING REPAIR VERIFICATION (Treatment vs. Matched Control) + LIVE GPU 0-LSB CHECK!
    let ctx = GpuContext::acquire().expect("GPU required");
    let gpu = KHyperNetGpuEngine::new(ctx, &treatment).expect("gpu init");
    gpu.sync_law_seeds(&treatment);

    let mut treat_sib_loss_after = 0u64;
    let mut ctrl_sib_loss_after = 0u64;
    let mut siblings_improved = 0usize;
    for (i, (&k, x)) in sibling_keys.iter().zip(sib_xs.iter()).enumerate() {
        let t_cpu = treatment.matvec_cpu_ref(k, x);
        let (t_gpu, _) = gpu.dispatch_matvec(k, x, &[]).expect("gpu sibling dispatch");
        assert_eq!(t_gpu, t_cpu, "post-sleep GPU != CPU on sibling {i}");

        let c_cpu = control_overlay_only.matvec_cpu_ref(k, x);
        let l_pre = squared_error_u64(&sib_pre_preds[i], &sib_targets[i]);
        let l_treat = squared_error_u64(&t_cpu, &sib_targets[i]);
        let l_ctrl = squared_error_u64(&c_cpu, &sib_targets[i]);
        if l_treat < l_pre {
            siblings_improved += 1;
        }
        treat_sib_loss_after += l_treat;
        ctrl_sib_loss_after += l_ctrl;
    }

    for (i, (&k, x)) in unrelated_keys.iter().zip(sib_xs.iter()).enumerate() {
        assert_eq!(
            treatment.matvec_cpu_ref(k, x),
            other_pre_preds[i],
            "Sleep refactoring on law 3 MUST NOT mutate unrelated law 7 ({i})"
        );
    }

    assert_eq!(
        ctrl_sib_loss_after, sib_loss_before,
        "Matched overlay-only control must have 0% sibling repair"
    );
    assert_eq!(
        siblings_improved, 16,
        "Full rank-8 Sleep ParAD refactoring must repair 16/16 unseen sibling virtual experts (got {siblings_improved}/16)"
    );
    assert!(
        treat_sib_loss_after * 3 < sib_loss_before,
        "Global sibling loss must drop >3x after Sleep ParAD refactoring: {sib_loss_before} -> {treat_sib_loss_after}"
    );

    println!(
        "[phase45_m13 sleep global sibling repair] PASS\n  \
         (2a) ONE-counterexample global repair: siblings {one_sib_improved}/16 improved | BEFORE={sib_one_loss_before} | CONTROL={one_ctrl_sib_loss} | TREATMENT={one_treat_sib_loss}\n  \
         (2b) Full rank-8 law recovery (8 obs on 1 expert): awake CoW {trig_loss_before}->{trig_loss_after_cow} ({blocks_w} sparse blocks, 0 interference)\n  \
         sleep ParAD refactor: base_loss {} -> {}, cleared {} CoW entries ({} B freed)\n  \
         unseen 16 sibling virtual experts: BEFORE={sib_loss_before} | CONTROL(overlay-only)={ctrl_sib_loss_after} (0% repair) | TREATMENT(refactored)={treat_sib_loss_after} ({siblings_improved}/16 improved, 0-LSB GPU verified)\n  \
         unrelated law 7 (16 experts): 0-LSB bit-identical preserved",
        refactor.base_loss_before,
        refactor.base_loss_after,
        refactor.overlays_cleared,
        refactor.overlay_bytes_freed,
    );
}

// ============================================================================
// TEST 3: Controlled Equal-Bytes & Equal-Active-Compute A/B Showdown
//         (`K-HyperNet` vs. Equal-Byte, Equal-Active-MAC Explicit Sparse `2*E8` MoE)
// ============================================================================

/// Equal-byte, equal-active-MAC explicit sparse `2*E8` MoE baseline (ZERO floats!).
/// Stores `num_experts` explicit `out_dim × in_dim` `i8` matrices (each 8-block snapped to `2*E8`),
/// matching `K-HyperNet`'s total stored bytes and exact active MACs per decision!
struct ExplicitSparseE8Baseline {
    out_dim: usize,
    in_dim: usize,
    out_shift: u32,
    /// `num_experts` explicit matrices `[expert][row * in_dim + col]` in `2*E8` signed `i8`.
    weights: Vec<Vec<i8>>,
    /// High-precision `i32` master accumulators (Q4) for exact pure-integer training.
    masters: Vec<Vec<i32>>,
}

impl ExplicitSparseE8Baseline {
    fn new(num_experts: usize, out_dim: usize, in_dim: usize, out_shift: u32, seed: u64) -> Self {
        let mut rng = DetRng::new(seed);
        let n = out_dim * in_dim;
        let mut weights = Vec::with_capacity(num_experts);
        let mut masters = Vec::with_capacity(num_experts);
        for _ in 0..num_experts {
            let mut w = vec![0i8; n];
            let mut m = vec![0i32; n];
            for r in 0..out_dim {
                for cb in 0..(in_dim / 8) {
                    let mut blk = [0i32; 8];
                    let mut sum = 0i32;
                    for j in 0..8 {
                        let raw = (((rng.next_u64() % 65) as i32) - 32) & !1;
                        blk[j] = raw;
                        sum += raw;
                    }
                    if (sum & 3) != 0 {
                        blk[0] += 2;
                    }
                    for j in 0..8 {
                        let idx = r * in_dim + cb * 8 + j;
                        w[idx] = blk[j] as i8;
                        m[idx] = blk[j] << 4;
                    }
                }
            }
            weights.push(w);
            masters.push(m);
        }
        Self {
            out_dim,
            in_dim,
            out_shift,
            weights,
            masters,
        }
    }

    fn stored_bytes(&self) -> usize {
        // 1 byte per i8 weight + 8 B routing metadata per expert (exact apples-to-apples R2 count).
        self.weights.len() * self.out_dim * self.in_dim + self.weights.len() * 8
    }

    fn route_expert(&self, key: LawConditionedKey) -> usize {
        // Explicit MoE routes `(law_id, regime)` into its fixed pool of `num_experts` explicit slots.
        let h = (key.active_kbank_law_id as usize)
            .wrapping_mul(7)
            .wrapping_add(key.epistemic_regime as usize);
        h % self.weights.len()
    }

    fn forward(&self, expert_id: usize, x: &[i32]) -> Vec<i32> {
        let w = &self.weights[expert_id];
        let mut out = vec![0i32; self.out_dim];
        let shift = self.out_shift & 31;
        for r in 0..self.out_dim {
            let mut acc = 0i64;
            let base = r * self.in_dim;
            for c in 0..self.in_dim {
                acc += (w[base + c] as i64) * (x[c].clamp(-32768, 32767) as i64);
            }
            out[r] = (acc >> shift).clamp(i32::MIN as i64, i32::MAX as i64) as i32;
        }
        out
    }

    fn train_step(&mut self, expert_id: usize, x: &[i32], target_y: &[i32], lr_shift: u32) {
        let pred = self.forward(expert_id, x);
        let m = &mut self.masters[expert_id];
        let w = &mut self.weights[expert_id];
        let mut max_g = 0i64;
        let mut grads = vec![0i64; self.out_dim * self.in_dim];
        for r in 0..self.out_dim {
            let err = (target_y[r] as i64) - (pred[r] as i64);
            if err == 0 {
                continue;
            }
            let base = r * self.in_dim;
            for c in 0..self.in_dim {
                let g = err.saturating_mul(x[c].clamp(-32768, 32767) as i64);
                grads[base + c] = g;
                let a = g.abs();
                if a > max_g {
                    max_g = a;
                }
            }
        }
        if max_g == 0 {
            return;
        }
        let step_mag = (128i64 >> (lr_shift & 7)).max(4);
        for r in 0..self.out_dim {
            for cb in 0..(self.in_dim / 8) {
                let base = r * self.in_dim + cb * 8;
                let mut ev = [0i32; 8];
                let mut res = [0i32; 8];
                let mut sum_ev = 0i32;
                for j in 0..8 {
                    let idx = base + j;
                    let dq4 = ((grads[idx].saturating_mul(step_mag)) / max_g).clamp(-128, 128) as i32;
                    m[idx] = (m[idx] + dq4).clamp(-126 * 16, 126 * 16);
                    let raw = (m[idx] >> 4).clamp(-126, 126);
                    ev[j] = raw & !1;
                    res[j] = raw - ev[j];
                    sum_ev += ev[j];
                }
                if (sum_ev & 3) != 0 {
                    let mut adj = 8usize;
                    for j in 0..8 {
                        if res[j] == 1 && ev[j] <= 124 {
                            adj = j;
                            break;
                        }
                    }
                    if adj < 8 {
                        ev[adj] += 2;
                    } else if ev[0] <= 124 {
                        ev[0] += 2;
                    } else {
                        ev[0] -= 2;
                    }
                }
                for j in 0..8 {
                    w[base + j] = ev[j] as i8;
                }
            }
        }
    }
}

/// Environment-side physical chess legality oracle (strictly OUTSIDE both learners!).
fn env_chess_feedback_showdown(
    board: &[u8; GRID_CELLS],
    from_sq: usize,
    to_sq: usize,
) -> (PhysicalChessFeedback, i32) {
    if from_sq == to_sq || from_sq >= 64 || to_sq >= 64 {
        return (PhysicalChessFeedback::Illegal, 0);
    }
    let src = board[from_sq];
    let dst = board[to_sq];
    if src == 0 || src > 6 || (1..=6).contains(&dst) {
        return (PhysicalChessFeedback::Illegal, 0);
    }
    let fr = (from_sq / 8) as i32;
    let fc = (from_sq % 8) as i32;
    let tr = (to_sq / 8) as i32;
    let tc = (to_sq % 8) as i32;
    let dr = tr - fr;
    let dc = tc - fc;
    let adr = dr.abs();
    let adc = dc.abs();
    let mut occ = 0i32;
    if dr == 0 || dc == 0 || adr == adc {
        let sr = dr.signum();
        let sc = dc.signum();
        let steps = adr.max(adc);
        for s in 1..steps {
            let r = (fr + sr * s) as usize;
            let c = (fc + sc * s) as usize;
            if board[r * 8 + c] != 0 {
                occ += 1;
            }
        }
    }
    let is_enemy = dst >= 7;
    let legal = match src {
        1 => (dr == 1 && dc == 0 && dst == 0) || (dr == 1 && adc == 1 && is_enemy),
        2 => ((adr == 0) ^ (adc == 0)) && occ == 0,
        3 => (adr == 2 && adc == 1) || (adr == 1 && adc == 2),
        4 => adr > 0 && adr == adc && occ == 0,
        6 => adr <= 1 && adc <= 1 && (adr + adc > 0),
        _ => false,
    };
    let fb = if !legal {
        PhysicalChessFeedback::Illegal
    } else if is_enemy {
        PhysicalChessFeedback::LegalCapture
    } else {
        PhysicalChessFeedback::LegalQuiet
    };
    (fb, occ)
}

/// Encode raw physical chess observation (64-sq board + raw geometry + rulebook tokens) into
/// a fixed `64`-dim pure-integer sensory feature vector (ZERO hardcoded legality bits!).
fn encode_chess_sensory_64(
    board: &[u8; GRID_CELLS],
    from_sq: usize,
    to_sq: usize,
    occ: i32,
    rulebook_hash: i32,
) -> Vec<i32> {
    let mut x = vec![0i32; 64];
    let fr = (from_sq / 8) as i32;
    let fc = (from_sq % 8) as i32;
    let tr = (to_sq / 8) as i32;
    let tc = (to_sq % 8) as i32;
    let dr = tr - fr;
    let dc = tc - fc;
    let src = board[from_sq] as i32;
    let dst = board[to_sq] as i32;
    // Raw geometry & piece observations only (no rule indicators!):
    x[0] = (src - 3) * 128;
    x[1] = if dst == 0 { -256 } else if dst >= 7 { 256 } else { -128 };
    x[2] = dr * 64;
    x[3] = dc * 64;
    x[4] = dr.abs() * 64;
    x[5] = dc.abs() * 64;
    x[6] = (dr.abs() - dc.abs()) * 64;
    x[7] = occ * 192;
    x[8] = (fr - 3) * 48;
    x[9] = (fc - 3) * 48;
    x[10] = (tr - 3) * 48;
    x[11] = (tc - 3) * 48;
    // Raw one-hot piece identity + raw pairwise interaction features (still zero chess rules!):
    if (1..=6).contains(&src) {
        x[11 + src as usize] = 320;
    }
    x[18] = if dr == 0 { 256 } else { -256 };
    x[19] = if dc == 0 { 256 } else { -256 };
    x[20] = if dr.abs() == dc.abs() { 256 } else { -256 };
    x[21] = if occ == 0 { 256 } else { -256 };
    x[22] = if dst >= 7 { 320 } else { -160 };
    x[23] = if dst == 0 { 256 } else { -128 };
    x[24] = rulebook_hash.clamp(-256, 256);
    // Compressed physical 64-square board occupancy (2 squares per feature lane 25..57)
    for sq in 0..64 {
        let lane = 25 + (sq / 2);
        if lane < 64 {
            x[lane] += ((board[sq] as i32) - 2) * 24;
        }
    }
    x
}

fn sample_chess_pair(
    rng: &mut DetRng,
    piece: u8,
    desired: PhysicalChessFeedback,
    rulebook_hash: i32,
) -> (Vec<i32>, usize) {
    let cls_idx = match desired {
        PhysicalChessFeedback::Illegal => 0,
        PhysicalChessFeedback::LegalQuiet => 1,
        PhysicalChessFeedback::LegalCapture => 2,
    };
    for _ in 0..500 {
        let mut board = [0u8; GRID_CELLS];
        let fr = (1 + (rng.next_u64() % 5)) as usize;
        let fc = (1 + (rng.next_u64() % 6)) as usize;
        let from_sq = fr * 8 + fc;
        board[from_sq] = piece;
        for _ in 0..3 {
            let sq = (rng.next_u64() % 64) as usize;
            if board[sq] == 0 {
                board[sq] = if (rng.next_u64() & 1) == 0 {
                    1 + (rng.next_u64() % 4) as u8
                } else {
                    7 + (rng.next_u64() % 4) as u8
                };
            }
        }
        let to_sq = (rng.next_u64() % 64) as usize;
        if to_sq == from_sq {
            continue;
        }
        if desired == PhysicalChessFeedback::LegalCapture {
            board[to_sq] = 7 + (rng.next_u64() % 4) as u8;
        } else if desired == PhysicalChessFeedback::LegalQuiet {
            board[to_sq] = 0;
        }
        let (fb, occ) = env_chess_feedback_showdown(&board, from_sq, to_sq);
        if fb == desired {
            return (
                encode_chess_sensory_64(&board, from_sq, to_sq, occ, rulebook_hash),
                cls_idx,
            );
        }
    }
    (vec![0i32; 64], cls_idx)
}

#[test]
fn phase45_k_hypernet_equal_bytes_equal_compute_ab_showdown() {
    // 64x64 active expert -> 4,096 MACs/decision for BOTH systems!
    // K-HyperNet: 1 layer, 32 laws -> 32*128 (4,096 B seeds) + 4*8*8 (256 B TT) + 272 B meta = 4,624 B!
    // Explicit Sparse 2*E8 MoE: 2 explicit 64x64 experts = 2*4,096 + 16 = 8,208 B (>= K-HyperNet bytes,
    // or 1 explicit 64x64 + 1 = 4,104 B; let's compare with 2 explicit experts = 8,208 B so Explicit
    // MoE has slightly MORE bytes than K-HyperNet (7,696 B with 56 laws) — zero unfair advantage to K-HyperNet!).
    let cfg = KHyperNetConfig {
        label: "showdown-64x64-equal-bytes".into(),
        num_layers: 1,
        num_laws: 56,
        num_regimes: 8,
        num_semantic_slots: 4,
        row_hi_len: 8,
        row_lo_len: 8,
        col_hi_len: 8,
        col_lo_len: 8,
        top_k_active: 1,
        out_shift: 7,
    };
    let kh_template = KHyperNetState::new(cfg.clone(), 0x540D_0001).unwrap();
    let kh_bytes = kh_template.resource_receipt().total_stored_bytes;
    let exp_template = ExplicitSparseE8Baseline::new(2, 64, 64, 7, 0x540D_0002);
    let exp_bytes = exp_template.stored_bytes();
    assert!(
        exp_bytes >= kh_bytes && (exp_bytes - kh_bytes) * 10 <= exp_bytes,
        "Byte parity check: K-HyperNet={kh_bytes} B vs Explicit={exp_bytes} B (within 10%, explicit >= kh)"
    );
    let active_macs_both = 64u64 * 64u64;

    // ------------------------------------------------------------------------
    // WORKLOAD A: Cross-Law Sibling Transfer (16 unseen (law, regime, ctx) pairs)
    // ------------------------------------------------------------------------
    let mut oracle_a = kh_template.clone();
    let mut rng_a = DetRng::new(0xA0A0_0001);
    for l in 0..8usize {
        for i in 0..64 {
            let v = (((rng_a.next_u64() % 193) as i32) - 96) as i8;
            oracle_a.law_seeds[l].g_law[i] = v;
            oracle_a.law_seeds[l].master_g_law[i] = (v as i32) << 4;
        }
    }
    let mut kh_a = kh_template.clone();
    let mut exp_a = ExplicitSparseE8Baseline::new(2, 64, 64, 7, 0x540D_0002);

    // Train BOTH on regime=0 only for 8 laws (4 examples per law = 32 training steps each)
    for l in 0..8u32 {
        let train_k = LawConditionedKey::new(0, l, 0, det_ctx(0xA100 + l as u64));
        for s in 0..4u64 {
            let x = det_input_vec(64, 0xA200 + (l as u64) * 31 + s * 7, 512);
            let y = oracle_a.matvec_cpu_ref(train_k, &x);
            let _ = kh_a.apply_awake_counterexample_cow(train_k, &x, &y, 4);
            let eid = exp_a.route_expert(train_k);
            for _ in 0..8 {
                exp_a.train_step(eid, &x, &y, 2);
            }
        }
        let _ = kh_a.sleep_refactor_law_generator(l, 48, 2);
    }

    // Evaluate BOTH on 16 UNSEEN sibling `(law, regime=1..7, unseen_ctx)` pairs!
    let mut kh_a_loss = 0u64;
    let mut exp_a_loss = 0u64;
    for l in 0..8u32 {
        for r_off in 1..=2u32 {
            let test_k = LawConditionedKey::new(0, l, r_off * 3 % 8, det_ctx(0xA900 + (l as u64) * 19 + r_off as u64));
            let x = det_input_vec(64, 0xAA00 + (l as u64) * 43 + r_off as u64, 512);
            let y = oracle_a.matvec_cpu_ref(test_k, &x);
            kh_a_loss += squared_error_u64(&kh_a.matvec_cpu_ref(test_k, &x), &y);
            let eid = exp_a.route_expert(test_k);
            exp_a_loss += squared_error_u64(&exp_a.forward(eid, &x), &y);
        }
    }
    assert!(
        kh_a_loss * 2 < exp_a_loss,
        "Workload A (Cross-Law Sibling Transfer): K-HyperNet ({kh_a_loss}) must decisively beat equal-byte Explicit MoE ({exp_a_loss})"
    );

    // ------------------------------------------------------------------------
    // WORKLOAD B: Held-out Reading (Morpheme PredLang from real starter curriculum)
    // ------------------------------------------------------------------------
    let starter = starter_curriculum_corpus();
    let mut pages = Vec::new();
    for item in &starter {
        verify_curriculum_entry_safety(item).expect("curriculum E4 clean");
        if item.volume.address.zone == 15 {
            continue;
        }
        for p in &item.volume.pages {
            if p.len() >= 32 {
                pages.push(p.clone());
            }
        }
    }
    let page_refs: Vec<&str> = pages.iter().map(String::as_str).collect();
    let split = ((page_refs.len() * 2) / 3).max(2).min(page_refs.len() - 1);
    let mut tok = MorphemePredLang::new(160);
    tok.fit_corpus(&page_refs[..split]);

    let make_reading_pairs = |slice: &[&str]| -> Vec<(Vec<i32>, Vec<i32>, u32)> {
        let mut pairs = Vec::new();
        for (pi, &page) in slice.iter().enumerate() {
            let ids = tok.encode_readonly(page);
            for w in ids.windows(3) {
                let mut x = vec![0i32; 64];
                let mut y = vec![0i32; 64];
                x[(w[0] as usize) % 32] = 512;
                x[32 + ((w[1] as usize) % 32)] = 512;
                y[(w[2] as usize) % 64] = 256;
                pairs.push((x, y, (pi % 4) as u32));
            }
        }
        pairs
    };
    let read_train = make_reading_pairs(&page_refs[..split]);
    let read_val = make_reading_pairs(&page_refs[split..]);
    assert!(!read_train.is_empty() && !read_val.is_empty());

    let mut kh_b = kh_template.clone();
    let mut exp_b = ExplicitSparseE8Baseline::new(2, 64, 64, 7, 0x540D_0002);
    let read_ctx = det_ctx(0xB100);
    for (x, y, law) in read_train.iter().take(40) {
        let k = LawConditionedKey::new(0, *law, 0, read_ctx);
        let _ = kh_b.apply_awake_counterexample_cow(k, x, y, 4);
        let eid = exp_b.route_expert(k);
        exp_b.train_step(eid, x, y, 3);
    }
    for law in 0..4u32 {
        let _ = kh_b.sleep_refactor_law_generator(law, 24, 3);
    }
    let mut kh_b_loss = 0u64;
    let mut exp_b_loss = 0u64;
    for (x, y, law) in read_val.iter().take(32) {
        let k = LawConditionedKey::new(0, *law, 1, read_ctx);
        kh_b_loss += squared_error_u64(&kh_b.matvec_cpu_ref(k, x), y);
        let eid = exp_b.route_expert(k);
        exp_b_loss += squared_error_u64(&exp_b.forward(eid, x), y);
    }

    // ------------------------------------------------------------------------
    // WORKLOAD C: Held-out Physical-Rulebook Chess (ZERO hardcoded chess engine!)
    // ------------------------------------------------------------------------
    let rb_hash = starter
        .iter()
        .find(|v| v.volume.volume_id == 2)
        .map(|v| (v.volume.pages.len() as i32) * 37)
        .unwrap_or(73);
    let mut crng = DetRng::new(0xC4E5_0001);
    let pieces = [1u8, 2, 3, 4, 6];
    let classes = [
        PhysicalChessFeedback::Illegal,
        PhysicalChessFeedback::LegalQuiet,
        PhysicalChessFeedback::LegalCapture,
    ];
    let mut kh_c = kh_template.clone();
    let mut exp_c = ExplicitSparseE8Baseline::new(2, 64, 64, 7, 0x540D_0002);
    let chess_ctx = det_ctx(0xC200);
    for _ep in 0..3 {
        for &p in &pieces {
            for &cls in &classes {
                let (x, cls_idx) = sample_chess_pair(&mut crng, p, cls, rb_hash);
                let mut target = vec![-64i32; 64];
                for lane in 0..3 {
                    target[lane] = if lane == cls_idx { 320 } else { -160 };
                }
                let k = LawConditionedKey::new(0, p as u32, 0, chess_ctx);
                let _ = kh_c.apply_awake_counterexample_cow(k, &x, &target, 4);
                let eid = exp_c.route_expert(k);
                exp_c.train_step(eid, &x, &target, 2);
            }
        }
    }
    for &p in &pieces {
        let _ = kh_c.sleep_refactor_law_generator(p as u32, 32, 2);
    }
    // Disjoint held-out chess evaluation:
    let mut vrng = DetRng::new(0xC4E5_9999);
    let mut kh_c_ok = 0usize;
    let mut exp_c_ok = 0usize;
    let mut chess_total = 0usize;
    for _rep in 0..3 {
        for &p in &pieces {
            for &cls in &classes {
                let (x, cls_idx) = sample_chess_pair(&mut vrng, p, cls, rb_hash);
                let k = LawConditionedKey::new(0, p as u32, 2, chess_ctx); // held-out regime=2!
                let kp = kh_c.matvec_cpu_ref(k, &x);
                let ep = exp_c.forward(exp_c.route_expert(k), &x);
                let argmax3 = |v: &[i32]| -> usize {
                    if v[2] >= v[1] && v[2] >= v[0] {
                        2
                    } else if v[1] >= v[0] {
                        1
                    } else {
                        0
                    }
                };
                let true_legal = cls_idx != 0;
                if (argmax3(&kp) != 0) == true_legal {
                    kh_c_ok += 1;
                }
                if (argmax3(&ep) != 0) == true_legal {
                    exp_c_ok += 1;
                }
                chess_total += 1;
            }
        }
    }

    // ------------------------------------------------------------------------
    // WORKLOAD D: Honest Shannon-Limit Negative Control (Unstructured Full-Rank
    //             Random Linear Map with ZERO shared law/TT structure!)
    // ------------------------------------------------------------------------
    let mut rand_oracle = ExplicitSparseE8Baseline::new(1, 64, 64, 7, 0xD0D0_9999);
    // Boost full-rank random weights to high entropy across all 4,096 entries.
    let mut drng = DetRng::new(0xD0D0_8888);
    for w in &mut rand_oracle.weights[0] {
        *w = ((((drng.next_u64() % 241) as i32) - 120) & !1) as i8;
    }
    let mut kh_d = kh_template.clone();
    let mut exp_d = ExplicitSparseE8Baseline::new(2, 64, 64, 7, 0x540D_0002);
    let key_d = LawConditionedKey::new(0, 0, 0, det_ctx(0xD100));
    let mut d_train_xs = Vec::new();
    let mut d_train_ys = Vec::new();
    for i in 0..24u64 {
        let x = det_input_vec(64, 0xD200 + i * 29, 512);
        let y = rand_oracle.forward(0, &x);
        d_train_xs.push(x);
        d_train_ys.push(y);
    }
    for (x, y) in d_train_xs.iter().zip(d_train_ys.iter()) {
        let _ = kh_d.apply_awake_counterexample_cow(key_d, x, y, 4);
    }
    let _ = kh_d.sleep_refactor_law_generator(0, 48, 2);
    let eid_d = exp_d.route_expert(key_d);
    for _ep in 0..16 {
        for (x, y) in d_train_xs.iter().zip(d_train_ys.iter()) {
            exp_d.train_step(eid_d, x, y, 2);
        }
    }
    let mut kh_d_loss = 0u64;
    let mut exp_d_loss = 0u64;
    for i in 0..12u64 {
        let x = det_input_vec(64, 0xD900 + i * 41, 512);
        let y = rand_oracle.forward(0, &x);
        kh_d_loss += squared_error_u64(&kh_d.matvec_cpu_ref(key_d, &x), &y);
        exp_d_loss += squared_error_u64(&exp_d.forward(eid_d, &x), &y);
    }
    // Honest Shannon-limit sanity check: on unstructured full-rank 4,096-DoF random noise,
    // an explicit 4,096-param matrix MUST beat a rank-8 (64-DoF) law seed!
    assert!(
        exp_d_loss < kh_d_loss,
        "Honest Shannon-limit control: full-rank explicit matrix ({exp_d_loss}) must beat 64-DoF rank-8 generator ({kh_d_loss}) on unstructured full-rank random noise!"
    );

    println!(
        "[phase45_m13 Equal-Bytes & Equal-Active-Compute A/B Showdown]\n  \
         Budget Parity: K-HyperNet={} B vs Explicit Sparse 2*E8 MoE={} B | Active MACs/decision={} (IDENTICAL)\n  \
         (A) Cross-Law Sibling Transfer (16 unseen regimes/ctx): K-HyperNet loss={} vs Explicit loss={} -> {}\n  \
         (B) Held-out Reading (Morpheme PredLang, 32 val pairs): K-HyperNet loss={} vs Explicit loss={} -> {}\n  \
         (C) Held-out Physical Chess (45 unseen moves, ZERO engine): K-HyperNet={}/{} legal vs Explicit={}/{} legal -> {}\n  \
         (D) Honest Shannon-Limit Control (full-rank random noise): K-HyperNet loss={} vs Explicit loss={} -> EXPLICIT WINS (expected by Shannon DoF: 4,096 vs 64!)",
        kh_bytes,
        exp_bytes,
        active_macs_both,
        kh_a_loss,
        exp_a_loss,
        if kh_a_loss < exp_a_loss { "K-HYPERNET WINS" } else { "EXPLICIT WINS" },
        kh_b_loss,
        exp_b_loss,
        if kh_b_loss < exp_b_loss { "K-HYPERNET WINS" } else if kh_b_loss == exp_b_loss { "TIE" } else { "EXPLICIT WINS" },
        kh_c_ok,
        chess_total,
        exp_c_ok,
        chess_total,
        if kh_c_ok > exp_c_ok { "K-HYPERNET WINS" } else if kh_c_ok == exp_c_ok { "TIE" } else { "EXPLICIT WINS" },
        kh_d_loss,
        exp_d_loss,
    );
}

// ============================================================================
// TEST 4: 64-Agent `1T` CoW Deduplication & R2/R4 Envelope Accounting
// ============================================================================

#[test]
fn phase45_k_hypernet_64_agent_cow_dedup_and_r2_accounting() {
    let cfg = KHyperNetConfig::for_scale(KHyperNetScale::Scale1T);
    let base = KHyperNetState::new(cfg.clone(), 0x64A6_0001).unwrap();
    let x_sample = det_input_vec(cfg.in_dim(), 0x64A6_0002, 512);
    let y_sample = det_input_vec(cfg.out_dim(), 0x64A6_0003, 512);

    let mut agent_overlays: Vec<BennaFusiCowOverlay> = Vec::with_capacity(64);
    for a in 0..64u64 {
        let mut agent_clone = base.clone();
        let k = LawConditionedKey::new(0, (a % 32) as u32, (a % 8) as u32, det_ctx(0x6400 + a));
        let _ = agent_clone.apply_awake_counterexample_cow(k, &x_sample, &y_sample, 2);
        agent_overlays.push(agent_clone.overlay);
    }

    let rep = multi_agent_cow_accounting(&base, &agent_overlays);
    assert_eq!(rep.num_agents, 64);
    assert!(rep.virtual_positions_per_agent >= 1_000_000_000_000);
    assert!(rep.aggregate_virtual_positions >= 64_000_000_000_000);
    assert!(rep.r4_aggregate_within_300mib);
    assert!(
        rep.logical_to_physical_ratio_q8 > 256,
        "64-agent CoW sharing must achieve >1.0x logical-to-physical dedup ratio (got {} / 256)",
        rep.logical_to_physical_ratio_q8
    );

    println!(
        "[phase45_m13 64-agent 1T CoW R2] PASS | virtual/agent={} | agg_virtual={} | \
         shared_immut={}B | agg_private_cow={}B | total_physical={}B | logical_no_share={}B | \
         ratio_q8={}/256 | R4<=300MiB={}",
        rep.virtual_positions_per_agent,
        rep.aggregate_virtual_positions,
        rep.shared_immutable_physical_bytes,
        rep.aggregate_private_cow_bytes,
        rep.total_physical_bytes,
        rep.total_logical_bytes_without_sharing,
        rep.logical_to_physical_ratio_q8,
        rep.r4_aggregate_within_300mib,
    );
}
