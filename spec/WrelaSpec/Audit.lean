/-
  WrelaSpec.Audit — Certified compiler axiom audit gate (Phases 1–11).

  Prints the exact Lean kernel axiom footprint of all curated top-level
  theorems across `AntiVacuity`, `WasmEncode`, `CompileDev`, `CompileDevSound`,
  `Rvsdg`, `RewriteRules`, `CompileProd`, `Schedules`, `FrontierAlgebra`,
  `FrontierOctonionTans`, `FrontierGeometry`, `FrontierSynth`, `Theorems`,
  `Render`, and `Gen`.
  Used by `spec/check-axioms.sh` to enforce that each audited theorem depends
  solely on Lean core axioms (`propext`, `Quot.sound`, `Classical.choice`).
-/
import WrelaSpec
import WrelaLang
import WrelaIR
import WrelaBackends
import WrelaVerify
import WrelaCore.OracleFrame
import WrelaBackends.Scanout

#print axioms WrelaBackends.scanout_word_limits
#print axioms WrelaBackends.wideAdd_value
#print axioms WrelaBackends.wideSquare_value
#print axioms WrelaBackends.wideRoot_trial
#print axioms WrelaIR.WordRegion.intern_resolves
#print axioms WrelaIR.WordRegion.intern_value
#print axioms WrelaVerify.WordCode.scalar_binary
#print axioms WrelaVerify.WordCode.scalar_choose
#print axioms WrelaVerify.WordCode.vector_binary
#print axioms WrelaIR.ScheduledPar.no_shared_kernel
#print axioms WrelaIR.WordRegion.fastBinary_eq
#print axioms WrelaIR.observe_display_sensor
#print axioms WrelaIR.WordRegion.deferred_sum
#print axioms WrelaBackends.WasmRegs.run_eq
#print axioms WrelaVerify.ExecutionPlan.evalDecoded_shallow
#print axioms WrelaVerify.ExecutionPlan.emitted_schedule
#print axioms WrelaVerify.ExecutionPlan.checkCommit_sound
#print axioms WrelaIR.WordRegion.clockPeriod_sound
#print axioms WrelaIR.WordRegion.paired_gather
#print axioms WrelaIR.WordRegion.packed_blend
#print axioms WrelaVerify.ExecutionPlan.emitted_artifacts
#print axioms WrelaVerify.transferComponent_sound

-- Phase 2: AntiVacuity
#print axioms WrelaSpec.compile_end_to_end
#print axioms WrelaSpec.compileSourceToWasm_valid_wire
#print axioms WrelaSpec.av_totality_and_wire_format
#print axioms WrelaSpec.av_termination_and_determinism
#print axioms WrelaSpec.av_inhabitation_all_features
#print axioms WrelaSpec.av_surface_lock_rejects_hints
#print axioms WrelaSpec.av_discrimination_witnesses
#print axioms WrelaSpec.av_noninterference_raw
#print axioms WrelaSpec.av_noninterference_observe_witness
#print axioms WrelaSpec.av_end_to_end_live_witness
#print axioms WrelaSpec.stateHashBytes_head_ne

-- Phase 1: WasmEncode + CompileDev*
#print axioms WrelaSpec.decode_encode_audit
#print axioms WrelaSpec.compileDev_total
#print axioms WrelaSpec.compileDev_sound_mem
#print axioms WrelaSpec.compileDev_sound
#print axioms WrelaSpec.compileDev_sound_step_mem
#print axioms WrelaSpec.compileDev_sound_step
#print axioms WrelaSpec.runtimeProgOk_witness

-- Foundational Theorems
#print axioms WrelaSpec.eval_preservation
#print axioms WrelaSpec.eval_deterministic
#print axioms WrelaSpec.scratch_noninterference
#print axioms WrelaSpec.evalStep_preserves
#print axioms WrelaSpec.evalStep_bounds_preservation

-- Hostile Render round-trip
#print axioms WrelaSpec.lex_parse_desugar_render
#print axioms WrelaSpec.lex_render
#print axioms WrelaSpec.lex_parse_desugar_render_string
#print axioms WrelaSpec.fnRoundTripOk_example
#print axioms WrelaSpec.fnRoundTripOk_fnWitness2

-- Verified Generator
#print axioms WrelaSpec.genRenderable_sound
#print axioms WrelaSpec.genRenderable_complete
#print axioms WrelaSpec.gen_covMask_activation_surf
#print axioms WrelaSpec.edgePool_contains_boundaries
#print axioms WrelaSpec.hamming_codewords_min_dist
#print axioms WrelaSpec.mutateByte_rejects_of_parse_none
#print axioms WrelaSpec.mutateByte_rejects_of_desugar_none

-- Phase 4: RVSDG, Certified Tier 1/2 Rewrite Rules, CompileProd, Prod Anti-Vacuity
#print axioms WrelaSpec.evalRvsdgExpr_lowerExpr
#print axioms WrelaSpec.evalRvsdgRegion_lowerStmt
#print axioms WrelaSpec.evalRvsdgStep_lowerProg
#print axioms WrelaSpec.progRefines_of_fnsBodyRefines
#print axioms WrelaSpec.applyTier1_sound
#print axioms WrelaSpec.applyTier2_sound
#print axioms WrelaSpec.loop_fusion_map
#print axioms WrelaSpec.loop_interchange_2d
#print axioms WrelaSpec.unbitslice_bitslice_id
#print axioms WrelaSpec.bitslice_xor_commute
#print axioms WrelaSpec.dot8_signMask_pushdown_left
#print axioms WrelaSpec.swizzle_xor_commute
#print axioms WrelaSpec.zero_skip_guard_hoist_dot
#print axioms WrelaSpec.dirty_bit_invariance
#print axioms WrelaSpec.morton_scratch_write_read_commute
#print axioms WrelaSpec.replayRewrites_sound
#print axioms WrelaSpec.validateWitness_sound
#print axioms WrelaSpec.compileProd_sound
#print axioms WrelaSpec.compileProd_strict_no_fallback
#print axioms WrelaSpec.prod_accepts_opt
#print axioms WrelaSpec.prod_rejects_sat_mutant
#print axioms WrelaSpec.lowerSliceMap_functional_equiv
#print axioms WrelaSpec.lowerSliceReduce_functional_equiv
#print axioms WrelaSpec.rvsdg_indep_stores_commute
#print axioms WrelaSpec.rvsdg_zero_skip_guard_satAdd16
#print axioms WrelaSpec.rvsdg_morton_scratch_store_noninterference
#print axioms WrelaSpec.rvsdg_indep_slice_maps_commute
#print axioms WrelaSpec.loop_indep_slice_commute
#print axioms WrelaSpec.zero_skip_dot_step_left
#print axioms WrelaSpec.morton_encode_injective
#print axioms WrelaSpec.aosToSoa_soaToAos
#print axioms WrelaSpec.dirty_bit_union_compose
#print axioms WrelaSpec.swizzle_and_commute

-- Phase 5: Explicit Lean per-target Schedules
#print axioms WrelaSpec.compileWithSchedule_sound
#print axioms WrelaSpec.compileWithSchedule_strict_no_fallback
#print axioms WrelaSpec.applyStep_sound
#print axioms WrelaSpec.runtimeProgOkBool_sound
#print axioms WrelaSpec.exportNamesOkBool_sound
#print axioms WrelaSpec.compileProdFromTrace_sound

-- Phase 8: 2-adic Algebra, Magic Division, F2 SLPs, FWHT, M4R, Demanded-Bits & RNS
#print axioms WrelaSpec.magicDiv_sound
#print axioms WrelaSpec.magicRem_sound
#print axioms WrelaSpec.oddInv2Adic_sound
#print axioms WrelaSpec.hensel_quad_lift_sound
#print axioms WrelaSpec.rivest_right_inv
#print axioms WrelaSpec.rivest_injective_mod
#print axioms WrelaSpec.rivest_poly_bijective
#print axioms WrelaSpec.evalF2Slp_xor
#print axioms WrelaSpec.f2Slp_equiv_of_basis
#print axioms WrelaSpec.fwht_involutive
#print axioms WrelaSpec.grayCode_diff_single_bit
#print axioms WrelaSpec.m4r_gray_table_sound
#print axioms WrelaSpec.absEvalExpr_sound
#print axioms WrelaSpec.demandedMask_elim_sound
#print axioms WrelaSpec.deadClamp_elim_sound
#print axioms WrelaSpec.laneNarrow_i16_to_i8_satAdd_exact
#print axioms WrelaSpec.rns_crt_roundtrip
#print axioms WrelaSpec.rns_homomorphism_add
#print axioms WrelaSpec.rns_homomorphism_mul
#print axioms WrelaSpec.carrySave_step_sound
#print axioms WrelaSpec.carrySave_fold_sound
#print axioms WrelaSpec.phase8_anti_vacuity_witnesses

-- Phase 9: Integral Octonions, Weyl W(E8) Folding, Swizzle 4-bit LUT MatMul & Fused tANS
#print axioms WrelaSpec.octonion_norm_mul
#print axioms WrelaSpec.octMul_conj_right
#print axioms WrelaSpec.octMul_conj_left
#print axioms WrelaSpec.octMul_left_cancel_conj
#print axioms WrelaSpec.octMul_right_cancel_conj
#print axioms WrelaSpec.octonion_moufang_middle
#print axioms WrelaSpec.octonion_spin8_triality_norms
#print axioms WrelaSpec.octMul_fixed_point_round_bound
#print axioms WrelaSpec.weylSignPerm_inv_exact
#print axioms WrelaSpec.weylSignPerm_preserves_2E8
#print axioms WrelaSpec.weylH4Block_involutive
#print axioms WrelaSpec.weylH4Block_preserves_norm
#print axioms WrelaSpec.weylH4x2_involutive
#print axioms WrelaSpec.weylH4x2_preserves_2E8
#print axioms WrelaSpec.weylUnfold_inv
#print axioms WrelaSpec.checkWeylChamberCert_sound
#print axioms WrelaSpec.lut4_matmul_exact
#print axioms WrelaSpec.lut4_xor_sign_pushdown
#print axioms WrelaSpec.v128_swizzle_lut4_lane_exact
#print axioms WrelaSpec.lut4_i16_accum_no_overflow
#print axioms WrelaSpec.tans_step_roundtrip
#print axioms WrelaSpec.tans_encode_total_of_check
#print axioms WrelaSpec.tans_stream_roundtrip
#print axioms WrelaSpec.fused_tans_weyl_dot_sound
#print axioms WrelaSpec.evalLane_dotI16_exact
#print axioms WrelaSpec.fused_tans_weyl_dot_v128_sound
#print axioms WrelaSpec.phase9_anti_vacuity_witnesses

-- Phase 10: Tropical Geometry (Farkas), Affine/Lipschitz SDFs, Positivstellensatz SOS, Ultrametric Morton
#print axioms WrelaSpec.farkas_tropical_min_prune_sound
#print axioms WrelaSpec.farkas_tropical_max_prune_sound
#print axioms WrelaSpec.tropical_minkowski_dist_sound
#print axioms WrelaSpec.affine_add_sound
#print axioms WrelaSpec.affine_sub_sound
#print axioms WrelaSpec.affine_interval_bound_sound
#print axioms WrelaSpec.affine_mul_fix16_sound
#print axioms WrelaSpec.lipschitz_segment_no_tunneling
#print axioms WrelaSpec.morton_block_skip_sound
#print axioms WrelaSpec.sos_ldlt_nonneg
#print axioms WrelaSpec.positivstellensatz_sdf_lower_bound_sound
#print axioms WrelaSpec.morton_ultrametric_triangle
#print axioms WrelaSpec.morton_xor_lca_depth_sound
#print axioms WrelaSpec.phase10_anti_vacuity_witnesses

-- Phase 11: Syndrome-Corrected Speculative SIMD, Bitsliced SAT/CEGIS, Sparsity Skip Trees, Re-Pair DAG & ZDD
#print axioms WrelaSpec.evalLane_satAdd8_no_overflow_exact
#print axioms WrelaSpec.syndrome_speculative_i8x16_sound
#print axioms WrelaSpec.bitslice_transpose_bit
#print axioms WrelaSpec.bitslice_transpose_invol
#print axioms WrelaSpec.bool_dag_equiv_sound
#print axioms WrelaSpec.sparsity_skip_tree_sound
#print axioms WrelaSpec.dag_monoid_homomorphism_sound
#print axioms WrelaSpec.zdd_count_sound
#print axioms WrelaSpec.zdd_weighted_sum_sound
#print axioms WrelaSpec.phase11_anti_vacuity_witnesses

-- Phase 12: Exact Symplectic Integrators, Verified Incremental Stencils, Yoneda Pass Fusion, Ramanujan Expanders & Pebble-Game Scheduling
#print axioms WrelaSpec.symplectic_shearQ_bijective
#print axioms WrelaSpec.symplectic_shearP_bijective
#print axioms WrelaSpec.symplectic_leapfrog_iter_bijective
#print axioms WrelaSpec.checkDirtyCovers_sound
#print axioms WrelaSpec.incremental_dirty_stencil_sound
#print axioms WrelaSpec.yoneda_pass_fusion_sound
#print axioms WrelaSpec.ramanujan_spectral_gap_cert_sound
#print axioms WrelaSpec.ramanujanC8Cert_valid
#print axioms WrelaSpec.pebble_schedule_sound
#print axioms WrelaSpec.phase12_anti_vacuity_witnesses

-- Phase 13: Parameterized MemoryLayout ABI & Certified Overflow-Free i32 Lowering
#print axioms WrelaSpec.segDisjoint_of_valid
#print axioms WrelaSpec.scratch_noninterference_layout
#print axioms WrelaSpec.eval_noninterference_layout
#print axioms WrelaSpec.exprInterval_sound
#print axioms WrelaSpec.binopFitsI32_sound
#print axioms WrelaSpec.compileDev_total_layout
#print axioms WrelaSpec.compileDev_sound_mem_layout
#print axioms WrelaSpec.compileDev_sound_step_mem_layout
#print axioms WrelaSpec.compileProd_sound_layout
#print axioms WrelaSpec.compileProdFromTrace_sound_layout
#print axioms WrelaSpec.phase13_anti_vacuity_witnesses

-- Phase 14: Speculative Proof-Carrying Superoptimization
#print axioms WrelaSpec.mkSpeculativeRegion_refines
#print axioms WrelaSpec.rns_crt_injective_251_253_255
#print axioms WrelaSpec.maskHigh17_zero_implies_range
#print axioms WrelaSpec.evalBinop_i32_div_eq_magic15
#print axioms WrelaSpec.evalBinop_i32_rem_eq_magic15
#print axioms WrelaSpec.spec_swar_i8x16_sound
#print axioms WrelaSpec.synthesizeSpecCert_valid
#print axioms WrelaSpec.checkSpecSyndromeCert_sound
#print axioms WrelaSpec.spec_superopt_accepts_sloppy_i8x16
#print axioms WrelaSpec.spec_superopt_rejects_leaky_syndrome

-- Phase 15: Unified DefectM Core, Relativistic Light-Cone Async Simulation & Exact Zero-Loss Distillation
#print axioms WrelaSpec.defectM_run_sound
#print axioms WrelaSpec.defectM_zero_exact
#print axioms WrelaSpec.defectSeq_sound
#print axioms WrelaSpec.defectSeq_metric_sound
#print axioms WrelaSpec.levinCascade_sound
#print axioms WrelaSpec.checkLevinCascadeFinite_sound
#print axioms WrelaSpec.defectWarpPar_sound
#print axioms WrelaSpec.specRuleToDefectM_sound
#print axioms WrelaSpec.swarI8x16Defect_sound
#print axioms WrelaSpec.mortonLcaDepth_le_iff
#print axioms WrelaSpec.chebyshevDist_lt_of_mortonLcaDepth
#print axioms WrelaSpec.light_cone_commutes
#print axioms WrelaSpec.sleeping_region_o1_skip
#print axioms WrelaSpec.checkLightConeCert_sound
#print axioms WrelaSpec.ballistic_skip_sound
#print axioms WrelaSpec.narrow_flux_defect_sound
#print axioms WrelaSpec.lightConeStrideDefect_sound
#print axioms WrelaSpec.evalAffBox_sound
#print axioms WrelaSpec.checkPruneStep_sound
#print axioms WrelaSpec.checkPruneSequence_sound
#print axioms WrelaSpec.verifyDistillCert_sound
#print axioms WrelaSpec.phase15_anti_vacuity_witnesses
#print axioms WrelaSpec.phase15_defect_anti_vacuity_witnesses

-- Phase 16: Certified Octonion-Ramanujan Networks, O(1) Reversible Credit & Robustness
#print axioms WrelaSpec.octonion_layer_exact_norm
#print axioms WrelaSpec.layer_bijective
#print axioms WrelaSpec.oct_ramanujan_stack_reversible
#print axioms WrelaSpec.reversible_credit_o1_memory
#print axioms WrelaSpec.cauchy_schwarz_8
#print axioms WrelaSpec.normSq8_add_le_sq
#print axioms WrelaSpec.normSq8_add_ge_sq
#print axioms WrelaSpec.e8_certified_robust_radius
#print axioms WrelaSpec.robustnessToDefectM_sound
#print axioms WrelaSpec.hamming84_min_distance_4
#print axioms WrelaSpec.hdc_ramanujan_crosstalk_bound
#print axioms WrelaSpec.phase16_anti_vacuity_witnesses

-- Phase 17: 24D Leech Lattice (Λ_24), Golay G_24 & Unified CliffordLane16 (PGA / Cl(0,8) Spinor8)
#print axioms WrelaSpec.golay24_weight_spectrum
#print axioms WrelaSpec.golay24_weight_div4
#print axioms WrelaSpec.golay24_min_distance_8
#print axioms WrelaSpec.golay24_corrects_3_errors
#print axioms WrelaSpec.golay24ParityDefect_sound
#print axioms WrelaSpec.leech24_min_norm_32
#print axioms WrelaSpec.leech24_type123_witnesses
#print axioms WrelaSpec.turynDecodeLeech24_valid
#print axioms WrelaSpec.cliffordSign_cocycle
#print axioms WrelaSpec.cliffordMul16_assoc
#print axioms WrelaSpec.pga16_assoc
#print axioms WrelaSpec.pga16_e0_nilpotent
#print axioms WrelaSpec.pga16_motor_preserves_distance
#print axioms WrelaSpec.cl08_gen_sq_neg_one
#print axioms WrelaSpec.cl08_gen_anticomm
#print axioms WrelaSpec.spinor8_interference_norm_conserved
#print axioms WrelaSpec.phase17_anti_vacuity_witnesses

-- Phase 18: Cellular Sheaf Cohomology (H^1), Discrete Morse Collapse & Holographic Octonion-Tropical MERA
#print axioms WrelaSpec.dotF2_matVec_adjoint
#print axioms WrelaSpec.coboundary0_adjoint
#print axioms WrelaSpec.sheafLaplacian0_vanishes_on_h0
#print axioms WrelaSpec.h1_obstruction_cert_sound
#print axioms WrelaSpec.morse_collapse_preserves_consistency
#print axioms WrelaSpec.checkDisentanglerIsometric_iff
#print axioms WrelaSpec.checkHoloTreeIsometric_iff
#print axioms WrelaSpec.octDot8_matVec_adjoint
#print axioms WrelaSpec.disentangler_preserves_dot
#print axioms WrelaSpec.mera_causal_cone_exact
#print axioms WrelaSpec.holo_defect_skip_sound
#print axioms WrelaSpec.mera_gauge_invariant
#print axioms WrelaSpec.phase18_anti_vacuity_witnesses

-- Phase 19: Landauer Garbage-Bit Rewind, Executable Gödel Machine & DreamCoder Sleep Promotion
#print axioms WrelaSpec.bijective_stmt_erasedBits_zero
#print axioms WrelaSpec.writeSegBytes_undo_exact
#print axioms WrelaSpec.evalStepLogged_equiv_evalStep
#print axioms WrelaSpec.landauer_rewind_exact
#print axioms WrelaSpec.landauer_multitick_rewind_exact
#print axioms WrelaSpec.bijective_stmt_zero_tape
#print axioms WrelaSpec.symplectic_shear_zero_tape
#print axioms WrelaSpec.godelSwitchCheck_sound
#print axioms WrelaSpec.godelSwitchCheck_compiles_sound
#print axioms WrelaSpec.promoteDefectCombinator_sound
#print axioms WrelaSpec.promotedDefectEval_exact
#print axioms WrelaSpec.phase19_anti_vacuity_witnesses

-- Phase 20: Certified Dual-Backend WebGPU (AuditWGSL = AuditWasm)
#print axioms WrelaSpec.tyToWgslTy_zeroFloat
#print axioms WrelaSpec.pairToU64_u64ToPair
#print axioms WrelaSpec.u64ToPair_pairToU64
#print axioms WrelaSpec.u64PairAdd_exact
#print axioms WrelaSpec.u64PairSub_exact
#print axioms WrelaSpec.u64PairXor_exact
#print axioms WrelaSpec.u64PairMul_exact
#print axioms WrelaSpec.vec4uToV128_v128ToVec4u
#print axioms WrelaSpec.wgslDot4I8Packed_exact
#print axioms WrelaSpec.applyWgslWriteOp_commute
#print axioms WrelaSpec.wgsl_order_independent
#print axioms WrelaSpec.wgsl_workgroup_atomicOr_order_independent
#print axioms WrelaSpec.wgslSubgroupAnyBallot_eq_false_iff
#print axioms WrelaSpec.wgsl_defect_ballot_sound
#print axioms WrelaSpec.compileWgsl_zero_float
#print axioms WrelaSpec.compileWgsl_sound_step
#print axioms WrelaSpec.compileWgsl_equiv_wasm
#print axioms WrelaSpec.compileWgsl_equiv_prod
#print axioms WrelaSpec.phase20_anti_vacuity_witnesses

-- Phase 21: Flash/OPFS Offloading, FactoredBrain Lazy Decay, & Cryptographic Proof-of-Lineage IVC
#print axioms WrelaSpec.lazy_decay_equiv_dense
#print axioms WrelaSpec.flash_delay_contract_deterministic
#print axioms WrelaSpec.mkVerifiedHoloDefectEntry_valid
#print axioms WrelaSpec.zero_ssd_defect_bypass_sound
#print axioms WrelaSpec.ccs_arithmetization_sound
#print axioms WrelaSpec.ivc_fold_preserves_satisfaction
#print axioms WrelaSpec.ivc_lineage_chain_sound
#print axioms WrelaSpec.phase21_anti_vacuity_witnesses

-- Phase 22: Declarative `.Wrela 2.0` Surface Language — AST, Lexer, LL(1)+Pratt Parser, & Hostile Round-Trip
#print axioms WrelaSpec.declTokenPair_safe
#print axioms WrelaSpec.declLex_joinBytes
#print axioms WrelaSpec.pratt_mul_binds_tighter_than_add
#print axioms WrelaSpec.pratt_cmp_non_assoc_rejects_chain
#print axioms WrelaSpec.pratt_cmp_parens_accepted
#print axioms WrelaSpec.pratt_prefix_prev_binds_tighter_than_sub
#print axioms WrelaSpec.pratt_shape_prec_move_diff_union
#print axioms WrelaSpec.decl_roundtrip_sound
#print axioms WrelaSpec.decl_roundtrip_sound_string
#print axioms WrelaSpec.declGen_100pct_grammar_coverage
#print axioms WrelaSpec.phase22_anti_vacuity_witnesses

-- Phase 23: Declarative Static Type, Index-Set, Clock, Shear, Flux, SOAC, Capacity, & Locality Checker
#print axioms WrelaSpec.checkIndexBounds_sound
#print axioms WrelaSpec.checkFieldLookup_inBounds
#print axioms WrelaSpec.checkEntityLookup_inBounds
#print axioms WrelaSpec.checkClocks_deterministic
#print axioms WrelaSpec.checkShearBijective_exact
#print axioms WrelaSpec.checkShearBijectiveWithLets_exact
#print axioms WrelaSpec.checkFluxConserving_zero_drift
#print axioms WrelaSpec.checkSoacDeterministic_sound
#print axioms WrelaSpec.inferLocalityRadius_le_declared
#print axioms WrelaSpec.phase23_anti_vacuity_witnesses

-- Phase 24: Certified Lowering (`DeclAST -> CoreAST/RVSDG -> AuditWasm & AuditWGSL`)
#print axioms WrelaSpec.layoutOfDecl_valid
#print axioms WrelaSpec.flux_wrap32_matches_atomicU32Add
#print axioms WrelaSpec.lowerShape_sound
#print axioms WrelaSpec.lowerDeclExpr_sound
#print axioms WrelaSpec.declLower_preserves_semantics
#print axioms WrelaSpec.declLower_laws_noninterfering
#print axioms WrelaSpec.declLower_wgsl_parity
#print axioms WrelaSpec.phase24_anti_vacuity_witnesses

-- Phase 25: Automatic Frontier Dispatch, `tune` Soundness Invariance, & Declarative-by-Default CLI
#print axioms WrelaSpec.compileDeclProd_strict_no_fallback
#print axioms WrelaSpec.declPipeline_both_targets_sound
#print axioms WrelaSpec.tune_semantics_invariant
#print axioms WrelaSpec.phase25_anti_vacuity_witnesses

-- Phase 26: Declarative Browser `SeedBundle` Lowering (`lowerBundle`) & Declarative `GodelSwitch`
#print axioms WrelaSpec.lowerBundle_budget_sound
#print axioms WrelaSpec.lowerBundle_rejects_oversized
#print axioms WrelaSpec.declGodelMutations_preserve_laws
#print axioms WrelaSpec.declGodelSwitch_sound
#print axioms WrelaSpec.phase26_anti_vacuity_witnesses

-- Phase 27: Grand End-to-End Declarative Closure (`DeclAudit`)
#print axioms WrelaSpec.decl_full_pipeline_closure
#print axioms WrelaSpec.decl_godel_closure_sound
#print axioms WrelaSpec.phase27_showcase_anti_vacuity

-- Phase 28: Per-Block Programmatic Formula Compression (`FormulaBank`), Dual-Space Execution, & Sleep Distillation
#print axioms WrelaSpec.wht_dual_eval_exact
#print axioms WrelaSpec.tt_factored_eval_exact
#print axioms WrelaSpec.formula_plus_residual_lossless
#print axioms WrelaSpec.lobe_meta_decode_exact
#print axioms WrelaSpec.sleep_distill_preserves_decisions
#print axioms WrelaSpec.formula_zero_ssd_bypass_sound
#print axioms WrelaSpec.formulaBypassDefectM_sound
#print axioms WrelaSpec.phase28_anti_vacuity_witnesses
#print axioms WrelaSpec.av_phase28_formula_bank

-- Phase 29: GPU-Accelerated Lemma & Superopt Miner (`wrela mine`) & Recursive `wrelac` Bootstrap
#print axioms WrelaSpec.av_phase29_gpu_miner

-- Phase 30: Rich-Type SoA ABI, Parallel `@workgroup_size(256)` AuditWGSL, Polyhedral Time-Skewed Tiling, & `v128` SIMD
#print axioms WrelaSpec.declAbi_slots_disjoint_and_inbounds
#print axioms WrelaSpec.flattenDeclTyCols_elemBytes_exact
#print axioms WrelaSpec.decodeRichVal_encodeRichVal
#print axioms WrelaSpec.declAbi_roundtrip_exact
#print axioms WrelaSpec.declAbi_vec3_roundtrip
#print axioms WrelaSpec.declAbi_record_soa_roundtrip
#print axioms WrelaSpec.declAbi_enum_soa_roundtrip
#print axioms WrelaSpec.declAbi_hv4k_roundtrip
#print axioms WrelaSpec.hv4k_xor_bind_self_inverse
#print axioms WrelaSpec.evalParSoacU32_neutral_right
#print axioms WrelaSpec.declWgslPar_zero_float
#print axioms WrelaSpec.declWgslPar_matches_sequential
#print axioms WrelaSpec.declWgslPar_flux_conserves_sum
#print axioms WrelaSpec.polyTileCert_sram_budget
#print axioms WrelaSpec.polyTile_matches_sequential
#print axioms WrelaSpec.polyTile_matches_sequential_stateHash
#print axioms WrelaSpec.polyTile_wgsl_zero_float
#print axioms WrelaSpec.declSimd_vectorize_exact
#print axioms WrelaSpec.declSimd_iter_reduction
#print axioms WrelaSpec.emitSimdAuditPair_disjoint_and_audited
#print axioms WrelaSpec.av_phase30_abi_par_polytile_simd

-- Phase 31: Compile-Time Inductive `law` Proof Checker (`DeclVerify`) & Certified O(1)-Memory Reversible AD (`DeclAD`)
#print axioms WrelaSpec.farkasInductiveCert_sound
#print axioms WrelaSpec.sosLyapunovCert_sound
#print axioms WrelaSpec.fluxConservation_wrapSum32_invariant
#print axioms WrelaSpec.fluxConservation_evalDeclLaw_sound
#print axioms WrelaSpec.farkasDecl_evalDeclLaw_sound
#print axioms WrelaSpec.sosDecl_evalDeclLaw_sound
#print axioms WrelaSpec.inductiveLawCert_sound
#print axioms WrelaSpec.staticallyProvedLaw_elision_sound
#print axioms WrelaSpec.reversibleAD_reconstructs_initial_state
#print axioms WrelaSpec.reversibleAD_exact_jacobian
#print axioms WrelaSpec.reversibleAD_matches_finite_diff
#print axioms WrelaSpec.landauerTape_reconstructs_initial_state
#print axioms WrelaSpec.landauerTape_revAd_zero_tape
#print axioms WrelaSpec.extractRevAdFromDecl_matches_evalDeclStep
#print axioms WrelaSpec.extractRevAdFromDecl_matches_evalDeclSteps
#print axioms WrelaSpec.lowerReversibleAdjoint_matches_evalDeclReverseAD
#print axioms WrelaSpec.reversibleAD_memory_constant
#print axioms WrelaSpec.av_phase31_verify_and_ad

-- Phase 32: Single Zero-Gap End-to-End Compiler Correctness Theorem (`EndToEndSound`)
#print axioms WrelaSpec.wrela_end_to_end_sound
#print axioms WrelaSpec.phase32_end_to_end_witness

-- Phase 33: Multi-Library Lake Split & `WrelaCore` Proof Kernel
#print axioms WrelaCore.readSpan_writeSpan_same
#print axioms WrelaCore.readSpan_writeSpan_disjoint
#print axioms WrelaCore.writeSpan_commute_disjoint
#print axioms WrelaCore.writeSpan_commute_disjoint_stateHash
#print axioms WrelaCore.writeSpan_preserves_WFLayout
#print axioms WrelaCore.MemLens.read_write_same
#print axioms WrelaCore.MemLens.read_write_disjoint
#print axioms WrelaCore.MemLens.write_preserves_WFLayout
#print axioms WrelaCore.decodeLE_encodeLE
#print axioms WrelaCore.encodeLE_decodeLE_bytes
#print axioms WrelaCore.decodeLEBytes_encodeLEBytes
#print axioms WrelaCore.encodeLEBytes_decodeLEBytes
#print axioms WrelaCore.ArithMode.evalAdd_comm
#print axioms WrelaCore.ArithMode.evalMul_comm
#print axioms WrelaCore.ArithMode.wrap_add_sub_cancel
#print axioms WrelaCore.bv32_sshiftRight_nonneg
#print axioms WrelaCore.bv32_sshiftRight_neg
#print axioms WrelaCore.bv64_sshiftRight_nonneg
#print axioms WrelaCore.foldl_add_comm_range
#print axioms WrelaCore.dotBv32_set_right
#print axioms WrelaCore.vecSubBv32_vecAddBv32_cancel
#print axioms WrelaCore.CheckM.ok_iff
#print axioms WrelaCore.CheckM.bind_ok_iff
#print axioms WrelaCore.Span.merge_comm
#print axioms WrelaCore.codec_nat_roundtrip
#print axioms WrelaCore.codec_int_roundtrip
#print axioms WrelaCore.codec_uint32_roundtrip
#print axioms WrelaCore.codec_uint64_roundtrip
#print axioms WrelaCore.codec_string_roundtrip
#print axioms WrelaCore.codec_list_roundtrip
#print axioms WrelaCore.codec_option_roundtrip
#print axioms WrelaCore.codec_prod_roundtrip
#print axioms WrelaCore.applyCertified_ok_iff
#print axioms WrelaCore.applyCertified_sound

-- Phase 34: Spanned Parser, Round-Trip, Real `Topology`, `DeclModule`, & Bidirectional `DeclElab`
#print axioms WrelaLang.two_pow_log2Floor_eq
#print axioms WrelaLang.isPow2_pos
#print axioms WrelaLang.SpaceKind.card_pos
#print axioms WrelaLang.prod_decode_encode
#print axioms WrelaLang.prod_encode_decode
#print axioms WrelaLang.morton2d_encode_lt
#print axioms WrelaLang.morton2d_decode_lt
#print axioms WrelaLang.morton2d_decode_encode
#print axioms WrelaLang.morton2d_encode_decode
#print axioms WrelaLang.grid2d_encode_lt
#print axioms WrelaLang.grid2d_decode_lt
#print axioms WrelaLang.grid2d_decode_encode
#print axioms WrelaLang.grid2d_encode_decode
#print axioms WrelaLang.morton3d_encode_lt
#print axioms WrelaLang.morton3d_decode_lt
#print axioms WrelaLang.morton3d_decode_encode
#print axioms WrelaLang.morton3d_encode_decode
#print axioms WrelaLang.grid3d_encode_lt
#print axioms WrelaLang.grid3d_decode_lt
#print axioms WrelaLang.grid3d_decode_encode
#print axioms WrelaLang.grid3d_encode_decode
#print axioms WrelaLang.neighborList_no_self_loop
#print axioms WrelaLang.neighborList_in_bounds
#print axioms WrelaLang.edgeList_in_bounds
#print axioms WrelaLang.edgeList_chebyshev_bound
#print axioms WrelaLang.edgeList_chebyshev_bound_euclidean
#print axioms WrelaLang.declSpanLex_joinBytes
#print axioms WrelaLang.decl_roundtrip_sound
#print axioms WrelaLang.monomorphizeWorld_no_remaining_imports
#print axioms WrelaLang.monomorphizeWorld_acyclic
#print axioms WrelaLang.monomorphizeWorld_self_cycle_err
#print axioms WrelaLang.monomorphizeWorld_no_imports_preserves
#print axioms WrelaLang.monomorphizeWorld_terminates_and_deterministic
#print axioms WrelaLang.elabDeclProg_sound

-- Phase 35: Unified Multi-Word `SoaLayout`, Honest `DeclEval` + `evalExactFrame`, & `CartridgeManifest`
#print axioms WrelaLang.declLeafByteSize_pos
#print axioms WrelaLang.flattenDeclTyCols_elemBytes_exact
#print axioms WrelaLang.soaLayout_all_lenses_disjoint_and_inbounds
#print axioms WrelaLang.soaLayout_elemSpan_disjoint
#print axioms WrelaLang.soaLayout_scalar_roundtrip
#print axioms WrelaLang.soaLayout_vec3_roundtrip
#print axioms WrelaLang.soaLayout_fiber8_roundtrip
#print axioms WrelaLang.soaLayout_leech24_roundtrip
#print axioms WrelaLang.soaLayout_hv4k_roundtrip
#print axioms WrelaLang.soaLayout_record_roundtrip
#print axioms WrelaLang.soaLayout_enum_roundtrip
#print axioms WrelaLang.isqrt_spec
#print axioms WrelaLang.isqrt_mono
#print axioms WrelaLang.cauchy_schwarz_3d_int
#print axioms WrelaLang.sdf_step_safe_3d
#print axioms WrelaLang.boxSdf3D_step_safe_3d
#print axioms WrelaLang.hv4k_xor_bind_self_inverse
#print axioms WrelaLang.hv4k_xor_bind_comm
#print axioms WrelaLang.hv4k_bundle_maj_idemp
#print axioms WrelaLang.hv4k_hamming_symm
#print axioms WrelaLang.hv4k_hamming_self
#print axioms WrelaLang.sat32_encode_decode_roundtrip
#print axioms WrelaLang.evalIntBinOp_xor_self_inverse_i32
#print axioms WrelaLang.evalIntBinOp_xor_self_inverse_sat32
#print axioms WrelaLang.evalExactFrame_len
#print axioms WrelaLang.witness_vec3_component_y
#print axioms WrelaLang.witness_3d_sdf_los_occlusion
#print axioms WrelaLang.witness_morton3d_4_neighbors
#print axioms WrelaLang.witness_hv4k_vsa_ops
#print axioms WrelaLang.witness_q15_complex_phasor
#print axioms WrelaLang.witness_sheaf_h1_obstruction
#print axioms WrelaLang.witness_htable_put_get_and_overflow
#print axioms WrelaLang.witness_pool_spawn_retire_reuse
#print axioms WrelaLang.witness_channel_push_pop_wrap
#print axioms WrelaLang.cartridgeManifest_codec_roundtrip
#print axioms WrelaLang.cartridgeManifest_codec_preserves_abiHash

-- Phase 36: Frozen 14-Node `ParIR`, `ParLower`, `ParPolyTile`, `ParObserve`/`ScanoutCert`,
--           `ParToScalar`, `ParSchedules`, `ParToWgsl`, `ParLawVerify`, & `ParAD`
#print axioms WrelaIR.fwht8_involutive_scaled
#print axioms WrelaIR.fwht8_self_adjoint
#print axioms WrelaIR.octMul8_unit_left_id
#print axioms WrelaIR.selectTopK_length_le
#print axioms WrelaIR.witness_parIR_linear_and_topk
#print axioms WrelaIR.evalTypedExpr_pure_mem
#print axioms WrelaIR.lowerToParIR_sound
#print axioms WrelaIR.lowerToParIR_steps_sound
#print axioms WrelaIR.parPolyTile_sram_budget
#print axioms WrelaIR.parPolyTile_local_halo_exact
#print axioms WrelaIR.parPolyTile_perm_invariant
#print axioms WrelaIR.parPolyTile_tiled_matches_global_K
#print axioms WrelaIR.parPolyTile_sound
#print axioms WrelaIR.parPolyTile_rejects_mismatched_stencil
#print axioms WrelaIR.evalParStmt_readOnly_preserves_state
#print axioms WrelaIR.observePipe_readOnly_stateHash
#print axioms WrelaIR.writeSpan_nonState_preserves_stateHash
#print axioms WrelaIR.observePipe_sram_budget
#print axioms WrelaIR.defectMSelectByte_bound
#print axioms WrelaIR.observePipe_defectM_coarse_bound
#print axioms WrelaIR.observePipe_defectM_exact_matches_evalExactFrame
#print axioms WrelaIR.observePipe_occlusion_blanket_invariant
#print axioms WrelaIR.observePipe_stone_wall_blind_control
#print axioms WrelaIR.witness_scanoutCert_checks
#print axioms WrelaIR.parToScalar_simd_exact
#print axioms WrelaIR.parToScalar_matches_parShear
#print axioms WrelaIR.parToScalar_iter_reduction
#print axioms WrelaIR.parToScalar_emits_v128_prefix
#print axioms WrelaIR.clockIsUnconditional_fires
#print axioms WrelaIR.witness_parToScalar_non_multiple_card
#print axioms WrelaIR.parGodelSwitch_sound
#print axioms WrelaIR.parLightCone_disjoint_regions
#print axioms WrelaIR.parLightCone_matches_lockstep
#print axioms WrelaIR.parLightCone_mem_async_eq_lockstep
#print axioms WrelaIR.applyTuneSchedule_sem_invariant
#print axioms WrelaIR.witness_parLightCone_separation
#print axioms WrelaBackends.parShear_wg_perm_invariant
#print axioms WrelaBackends.parToWgsl_matches_evalParIR
#print axioms WrelaBackends.parToWgsl_matches_evalDeclStep
#print axioms WrelaBackends.parToWgsl_workgroup_256_and_sram
#print axioms WrelaBackends.witness_parToWgsl_zero_float_and_passes
#print axioms WrelaVerify.parEdgeFlux_single_mem_conserves_sum32
#print axioms WrelaVerify.evalParStmt_conserves_colSum32
#print axioms WrelaVerify.evalParIR_conserves_colSum32_all_ticks
#print axioms WrelaVerify.parFarkas_cert_sound
#print axioms WrelaVerify.parFarkas_linear_comb_nonneg
#print axioms WrelaVerify.parSosLyapunov_nonneg
#print axioms WrelaVerify.parLawCert_sound
#print axioms WrelaVerify.witness_parLawVerify_accept_and_reject
#print axioms WrelaVerify.parAD_reconstructs_parStmt_lanes
#print axioms WrelaVerify.parAD_reconstructs_state
#print axioms WrelaVerify.parAD_exact_jacobian
#print axioms WrelaVerify.parAD_blanket_safe
#print axioms WrelaVerify.parAD_memory_constant
#print axioms WrelaVerify.negatePureKernel_exact_neg
#print axioms WrelaVerify.witness_parAD_blanket_and_65k_constant_mem

-- SSA, binary codecs, execution and framing
#print axioms WrelaIR.lowerParToScalarIR_wf
#print axioms WrelaIR.passCSE_sound
#print axioms WrelaIR.passDSE_sound
#print axioms WrelaIR.passIntervalNarrow_sound
#print axioms WrelaIR.passStrengthReduce_sound
#print axioms WrelaIR.witness_scalarRewrites_licm_fuel_reduction
#print axioms WrelaIR.witness_scalarRewrites_real_fuel_reduction
#print axioms WrelaBackends.decode_encode_wasmV2
#print axioms WrelaBackends.lowerParToWasmV2_matches_evalParIRSteps
#print axioms WrelaBackends.witness_wasmV2_v128_and_roundtrip
#print axioms WrelaBackends.decode_emit_wgsl
#print axioms WrelaBackends.wgsl_text_zero_float
#print axioms WrelaCore.oracleFrame_roundtrip
#print axioms WrelaVerify.wrela_v2_end_to_end_sound
#print axioms WrelaCore.Mem.readSpan_eq_bytes
#print axioms WrelaCore.Mem.writeSpan_eq_bytes
#print axioms WrelaCore.stateHashBytes_eq_array
#print axioms WrelaVerify.declaredSumLaw_sound
#print axioms WrelaVerify.certifiedLaw_observed
#print axioms WrelaVerify.decodedWasm_commitTrace
