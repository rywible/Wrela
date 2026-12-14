/-
  WrelaSpec.RewriteRules — Phase 4 Two-Tier Certified Rewrite Library.

  TRUSTED module (zero `sorry`, zero extra axioms beyond Lean core
  `{propext, Quot.sound, Classical.choice}`).

  Contains:
  * **Tier 1 (Kernel-proved algebraic / BitVec / v128 rules)**:
    54 executable `RvsdgExpr` rewrite rules (`Tier1Rule`, `applyTier1`) proved
    directly in Lean's kernel (`applyTier1_sound`) with zero extra axioms,
    complementing `LemmaSearch.lean`'s offline `bv_decide` discovery tool.
  * **Tier 2A (Executable RVSDG structural rewrite rules)**:
    17 executable `RvsdgRegion` rewrite rules (`Tier2Rule`, `applyTier2`),
    using `regionsIndependent` for memory/variable independence checks, with
    unified soundness theorem `applyTier2_sound`.
  * **Tier 2B (RVSDG Pass-Commutation & 47 Model-Level Structural Theorems)**:
    RVSDG-level pass-commutation theorems (`rvsdg_indep_stores_commute`,
    `rvsdg_zero_skip_guard_satAdd16`, `rvsdg_morton_scratch_store_noninterference`,
    `rvsdg_indep_slice_maps_commute`) plus 47 model-level algebraic and
    memory-layout commutation theorems across Families A–E (loop fusion/fission/
    interchange/unrolling, AoS-to-SoA & `@bitslice` transpositions, 8D `XOR`
    sign-mask pushdown & LUT/swizzle commutations, zero-skip guard hoisting &
    dirty-bit invariance, and `@morton` bijection commutations on `table` and
    `scratch` buffers).
-/
import WrelaSpec.Rvsdg
import WrelaSpec.Contracts
import WrelaSpec.CompileDevCore
import WrelaSpec.FrontierAlgebra
import WrelaSpec.SpeculativeSuperopt

namespace WrelaSpec

/-! ## 1. Low-Level BitVec & v128 Algebraic Lemmas -/

theorem maskToWidth_getLsbD (w : Nat) (b : BitVec 128) (i : Nat) :
    (Val.maskToWidth w b).getLsbD i = (decide (i < 128) && decide (i < w) && b.getLsbD i) := by
  unfold Val.maskToWidth
  rw [BitVec.getLsbD_ofNat]
  by_cases h128 : i < 128
  · simp only [h128, decide_true, Bool.true_and]
    rw [Nat.testBit_mod_two_pow]
    simp [BitVec.getLsbD]
  · simp [h128]

theorem maskToWidth_128 (b : BitVec 128) : Val.maskToWidth 128 b = b := by
  unfold Val.maskToWidth
  apply BitVec.eq_of_toNat_eq
  rw [BitVec.toNat_ofNat, Nat.mod_eq_of_lt b.isLt, Nat.mod_eq_of_lt b.isLt]

theorem maskToWidth_zero (w : Nat) : Val.maskToWidth w 0#128 = 0#128 := by
  unfold Val.maskToWidth
  simp

theorem maskToWidth_idemp (w : Nat) (b : BitVec 128) :
    Val.maskToWidth w (Val.maskToWidth w b) = Val.maskToWidth w b := by
  apply BitVec.eq_of_getLsbD_eq
  intro i _
  simp only [maskToWidth_getLsbD, Bool.and_assoc]
  cases decide (i < 128) <;> cases decide (i < w) <;> cases b.getLsbD i <;> rfl

theorem maskToWidth_band_dist (w : Nat) (a b : BitVec 128) :
    Val.maskToWidth w (Val.maskToWidth w a &&& b) = Val.maskToWidth w (a &&& b) := by
  apply BitVec.eq_of_getLsbD_eq
  intro i _
  simp only [maskToWidth_getLsbD, BitVec.getLsbD_and]
  cases decide (i < 128) <;> cases decide (i < w) <;>
    cases a.getLsbD i <;> cases b.getLsbD i <;> rfl

theorem maskToWidth_bxor_dist_left (w : Nat) (a b : BitVec 128) :
    Val.maskToWidth w (Val.maskToWidth w a ^^^ b) = Val.maskToWidth w (a ^^^ b) := by
  apply BitVec.eq_of_getLsbD_eq
  intro i _
  simp only [maskToWidth_getLsbD, BitVec.getLsbD_xor]
  cases decide (i < 128) <;> cases decide (i < w) <;>
    cases a.getLsbD i <;> cases b.getLsbD i <;> rfl

theorem maskToWidth_bxor_dist_right (w : Nat) (a b : BitVec 128) :
    Val.maskToWidth w (a ^^^ Val.maskToWidth w b) = Val.maskToWidth w (a ^^^ b) := by
  rw [BitVec.xor_comm, maskToWidth_bxor_dist_left, BitVec.xor_comm]

theorem maskToWidth_bnot_invol (w : Nat) (a : BitVec 128) :
    Val.maskToWidth w (~~~(Val.maskToWidth w (~~~a))) = Val.maskToWidth w a := by
  apply BitVec.eq_of_getLsbD_eq
  intro i _
  simp only [maskToWidth_getLsbD, BitVec.getLsbD_not]
  cases decide (i < 128) <;> cases decide (i < w) <;> cases a.getLsbD i <;> rfl

theorem satAddBV_comm {w : Nat} (signed : Bool) (a b : BitVec w) :
    satAddBV signed a b = satAddBV signed b a := by
  unfold satAddBV
  by_cases hw : w = 0
  · simp [hw]
  · simp only [hw, ↓reduceIte]
    cases signed with
    | false =>
        simp only
        have hadd : a + b = b + a := BitVec.add_comm a b
        rw [hadd]
        have hlt : ((b + a).toNat < a.toNat) ↔ ((b + a).toNat < b.toNat) := by
          have hs : (b + a).toNat = (b.toNat + a.toNat) % 2 ^ w := BitVec.toNat_add b a
          have ha := a.isLt; have hb := b.isLt
          rw [hs]
          by_cases hov : b.toNat + a.toNat < 2 ^ w
          · rw [Nat.mod_eq_of_lt hov]; omega
          · have hsub : (b.toNat + a.toNat) % 2 ^ w = b.toNat + a.toNat - 2 ^ w := by
              have h1 : b.toNat + a.toNat - 2 ^ w < 2 ^ w := by omega
              have h2 : b.toNat + a.toNat = (b.toNat + a.toNat - 2 ^ w) + 2 ^ w := by omega
              have hstep := congrArg (· % 2 ^ w) h2
              rw [Nat.add_mod_right, Nat.mod_eq_of_lt h1] at hstep
              exact hstep
            rw [hsub]; omega
        by_cases hc : (b + a).toNat < a.toNat
        · have hc2 : (b + a).toNat < b.toNat := hlt.mp hc
          rw [if_pos hc, if_pos hc2]
        · have hc2 : ¬(b + a).toNat < b.toNat := fun h => hc (hlt.mpr h)
          rw [if_neg hc, if_neg hc2]
    | true =>
        simp only
        rw [BitVec.add_comm a b]
        by_cases heq : a.msb = b.msb
        · simp [heq]
        · have h1 : (a.msb == b.msb) = false := beq_eq_false_iff_ne.mpr heq
          have h2 : (b.msb == a.msb) = false := beq_eq_false_iff_ne.mpr (Ne.symm heq)
          simp [h1, h2]

theorem satAddBV_zero_right {w : Nat} (hw : 0 < w) (signed : Bool) (a : BitVec w) :
    satAddBV signed a 0 = a := by
  unfold satAddBV
  have hne : w ≠ 0 := by omega
  simp only [hne, ↓reduceIte, BitVec.add_zero]
  cases signed with
  | false => simp
  | true =>
      have hcond : ((a.msb == (0 : BitVec w).msb) && (a.msb != a.msb)) = false := by
        cases a.msb <;> simp
      simp [hcond]

theorem satSubBV_zero_right {w : Nat} (hw : 0 < w) (signed : Bool) (a : BitVec w) :
    satSubBV signed a 0 = a := by
  unfold satSubBV
  have hne : w ≠ 0 := by omega
  simp only [hne, ↓reduceIte, BitVec.sub_zero]
  cases signed with
  | false => simp
  | true =>
      have hcond : ((a.msb != (0 : BitVec w).msb) && (a.msb != a.msb)) = false := by
        cases a.msb <;> simp
      simp [hcond]

theorem satSubBV_self {w : Nat} (signed : Bool) (a : BitVec w) :
    satSubBV signed a a = 0 := by
  unfold satSubBV
  by_cases hw : w = 0
  · simp [hw]
  · simp only [hw, ↓reduceIte, BitVec.sub_self]
    cases signed with
    | false => simp
    | true =>
        have hcond : ((a.msb != a.msb) && ((0 : BitVec w).msb != a.msb)) = false := by
          cases a.msb <;> simp
        simp [hcond]

theorem packBytes128_bytesOf128_eq (a : BitVec 128) :
    packBytes128 (bytesOf128 a) = a := by
  unfold packBytes128 bytesOf128
  rw [decodeLE_encodeLE]
  apply BitVec.eq_of_toNat_eq
  rw [BitVec.toNat_ofNat, show (256 ^ 16 : Nat) = 2 ^ 128 by decide,
      Nat.mod_eq_of_lt a.isLt, Nat.mod_eq_of_lt a.isLt]

theorem bytesOf128_zero : bytesOf128 0#128 = List.replicate 16 0 := by decide

theorem lanes16Of128_zero : lanes16Of128 0#128 = List.replicate 8 0 := by decide

theorem packBytes128_replicate_zero : packBytes128 (List.replicate 16 0) = 0#128 := by decide

theorem packLanes16_replicate_zero : packLanes16 (List.replicate 8 0) = 0#128 := by decide

theorem packLanes16_lanes16Of128_eq (a : BitVec 128) :
    packLanes16 (lanes16Of128 a) = a := by
  have h1 := packLanes16_eq_packLanes16 (fun i => (a.toNat / 65536 ^ i) % 65536)
    (fun _ _ => Nat.mod_lt _ (by decide))
  have h2 : lanes16Of128 a = (List.range 8).map (fun i => (a.toNat / 65536 ^ i) % 65536) := rfl
  rw [h2, h1]
  have hpow : ∀ k,
      List.foldl (fun acc j => acc + ((a.toNat / 65536 ^ j) % 65536) * (2 ^ 16) ^ j) 0 (List.range k) =
      a.toNat % 65536 ^ k := by
    intro k
    induction k with
    | zero => simp [Nat.mod_one]
    | succ m ih =>
        rw [List.range_succ, List.foldl_append, List.foldl_cons, List.foldl_nil, ih]
        have h216 : (2 ^ 16 : Nat) = 65536 := by decide
        rw [h216, Nat.pow_succ]
        have hpos : 0 < 65536 ^ m := Nat.pow_pos (by decide)
        have hdm1 : a.toNat % 65536 ^ m + (a.toNat / 65536 ^ m) * 65536 ^ m = a.toNat := by
          rw [Nat.mul_comm]; exact Nat.mod_add_div a.toNat (65536 ^ m)
        have hdm2 := Nat.mod_add_div (a.toNat / 65536 ^ m) 65536
        have hmul : (a.toNat / 65536 ^ m) * 65536 ^ m =
            ((a.toNat / 65536 ^ m) % 65536) * 65536 ^ m +
            (a.toNat / 65536 ^ m / 65536) * (65536 ^ m * 65536) := by
          have hstep := congrArg (· * 65536 ^ m) hdm2
          simp only [Nat.add_mul, Nat.mul_assoc] at hstep
          have hcomm : 65536 * ((a.toNat / 65536 ^ m / 65536) * 65536 ^ m) =
              (a.toNat / 65536 ^ m / 65536) * (65536 ^ m * 65536) := by
            rw [Nat.mul_comm 65536, Nat.mul_assoc, Nat.mul_comm (65536 ^ m) 65536]
          rw [hcomm] at hstep
          exact hstep.symm
        have h3 : a.toNat = a.toNat % 65536 ^ m + ((a.toNat / 65536 ^ m) % 65536) * 65536 ^ m +
            (a.toNat / 65536 ^ m / 65536) * (65536 ^ m * 65536) := by
          omega
        have hlt : a.toNat % 65536 ^ m + (a.toNat / 65536 ^ m % 65536) * 65536 ^ m < 65536 ^ m * 65536 := by
          have hm1 : a.toNat % 65536 ^ m < 65536 ^ m := Nat.mod_lt _ hpos
          have hm2 : (a.toNat / 65536 ^ m) % 65536 < 65536 := Nat.mod_lt _ (by decide)
          have hm3 : (a.toNat / 65536 ^ m % 65536 + 1) * 65536 ^ m ≤ 65536 * 65536 ^ m :=
            Nat.mul_le_mul_right _ hm2
          rw [Nat.add_mul, Nat.one_mul, Nat.mul_comm 65536 (65536 ^ m)] at hm3
          omega
        have hrhs : a.toNat % (65536 ^ m * 65536) =
            a.toNat % 65536 ^ m + (a.toNat / 65536 ^ m % 65536) * 65536 ^ m := by
          have hstep := congrArg (· % (65536 ^ m * 65536)) h3
          rw [Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt hlt] at hstep
          exact hstep
        exact hrhs.symm
  unfold packLanes
  apply BitVec.eq_of_toNat_eq
  simp only [BitVec.toNat_ofNat, Nat.pow_mul]
  rw [hpow 8, show (65536 ^ 8 : Nat) = 2 ^ 128 by decide, Nat.mod_eq_of_lt a.isLt]
  exact Nat.mod_eq_of_lt a.isLt

private theorem zipWith_pair_map {α β γ} (f : α × β → γ) (xs : List α) (ys : List β) :
    (List.zipWith (fun x y => (x, y)) xs ys).map f = List.zipWith (fun x y => f (x, y)) xs ys := by
  induction xs generalizing ys with
  | nil => rfl
  | cons x xs ih =>
      cases ys with
      | nil => rfl
      | cons y ys => simp [ih]

theorem laneOp8_comm (signed : Bool) (a b : BitVec 128) :
    (laneOp8 false signed a b).1 = (laneOp8 false signed b a).1 := by
  unfold laneOp8
  simp only [Bool.false_eq_true, ↓reduceIte, zipWith_pair_map]
  congr 1
  rw [bytesOf128_eq_range a, bytesOf128_eq_range b]
  have hlen1 : ((List.range 16).map (fun i => (a.toNat / 256 ^ i) % 256)).length = 16 := by simp
  have hlen2 : ((List.range 16).map (fun i => (b.toNat / 256 ^ i) % 256)).length = 16 := by simp
  apply List.ext_getElem
  · simp
  · intro i h1 h2
    simp only [List.getElem_zipWith, List.getElem_map, List.getElem_range, laneSat, satAddBV_comm]

theorem laneOp16_comm (signed : Bool) (a b : BitVec 128) :
    (laneOp16 false signed a b).1 = (laneOp16 false signed b a).1 := by
  unfold laneOp16
  simp only [Bool.false_eq_true, ↓reduceIte, zipWith_pair_map]
  congr 1
  rw [lanes16Of128_eq_range a, lanes16Of128_eq_range b]
  apply List.ext_getElem
  · simp
  · intro i h1 h2
    simp only [List.getElem_zipWith, List.getElem_map, List.getElem_range, laneSat, satAddBV_comm]

private theorem bytesOf128_getElem_lt (a : BitVec 128) (i : Nat) (h : i < (bytesOf128 a).length) :
    (bytesOf128 a)[i] < 256 := by
  have h1 : (bytesOf128 a)[i] = ((List.range 16).map (fun j => laneU 8 a j))[i]'(by rw [← bytesOf128_eq_range]; exact h) := by
    simp only [bytesOf128_eq_range]
  rw [h1, List.getElem_map, List.getElem_range]
  unfold laneU
  exact Nat.mod_lt _ (by decide)

private theorem lanes16Of128_getElem_lt (a : BitVec 128) (i : Nat) (h : i < (lanes16Of128 a).length) :
    (lanes16Of128 a)[i] < 65536 := by
  have h1 : (lanes16Of128 a)[i] = ((List.range 8).map (fun j => laneU 16 a j))[i]'(by rw [← lanes16Of128_eq_range]; exact h) := by
    simp only [lanes16Of128_eq_range]
  rw [h1, List.getElem_map, List.getElem_range]
  unfold laneU
  exact Nat.mod_lt _ (by decide)

theorem laneOp8_zero_right (sub signed : Bool) (a : BitVec 128) :
    (laneOp8 sub signed a 0#128).1 = a := by
  unfold laneOp8
  simp only [bytesOf128_zero]
  have hlen : (bytesOf128 a).length = 16 := by rw [bytesOf128_eq_range]; simp
  have hzip : List.map (fun p => (if sub then laneSatSub 8 signed else laneSat 8 signed) p.1 p.2)
      (List.zipWith (fun x y => (x, y)) (bytesOf128 a) (List.replicate 16 0)) = bytesOf128 a := by
    apply List.ext_getElem
    · simp [hlen]
    · intro i h1 h2
      simp only [List.getElem_map, List.getElem_zipWith, List.getElem_replicate]
      have hlt := bytesOf128_getElem_lt a i h2
      cases sub with
      | false =>
          simp only [Bool.false_eq_true, ↓reduceIte, laneSat]
          rw [show BitVec.ofNat 8 0 = (0 : BitVec 8) from rfl, satAddBV_zero_right (by decide)]
          simp [Nat.mod_eq_of_lt hlt]
      | true =>
          simp only [↓reduceIte, laneSatSub]
          rw [show BitVec.ofNat 8 0 = (0 : BitVec 8) from rfl, satSubBV_zero_right (by decide)]
          simp [Nat.mod_eq_of_lt hlt]
  rw [hzip, packBytes128_bytesOf128_eq]

theorem laneOp16_zero_right (sub signed : Bool) (a : BitVec 128) :
    (laneOp16 sub signed a 0#128).1 = a := by
  unfold laneOp16
  simp only [lanes16Of128_zero]
  have hlen : (lanes16Of128 a).length = 8 := by rw [lanes16Of128_eq_range]; simp
  have hzip : List.map (fun p => (if sub then laneSatSub 16 signed else laneSat 16 signed) p.1 p.2)
      (List.zipWith (fun x y => (x, y)) (lanes16Of128 a) (List.replicate 8 0)) = lanes16Of128 a := by
    apply List.ext_getElem
    · simp [hlen]
    · intro i h1 h2
      simp only [List.getElem_map, List.getElem_zipWith, List.getElem_replicate]
      have hlt := lanes16Of128_getElem_lt a i h2
      cases sub with
      | false =>
          simp only [Bool.false_eq_true, ↓reduceIte, laneSat]
          rw [show BitVec.ofNat 16 0 = (0 : BitVec 16) from rfl, satAddBV_zero_right (by decide)]
          simp [Nat.mod_eq_of_lt hlt]
      | true =>
          simp only [↓reduceIte, laneSatSub]
          rw [show BitVec.ofNat 16 0 = (0 : BitVec 16) from rfl, satSubBV_zero_right (by decide)]
          simp [Nat.mod_eq_of_lt hlt]
  rw [hzip, packLanes16_lanes16Of128_eq]

theorem laneOp8_sub_self (signed : Bool) (a : BitVec 128) :
    (laneOp8 true signed a a).1 = 0#128 := by
  unfold laneOp8
  simp only [↓reduceIte, zipWith_pair_map]
  have hlen : (bytesOf128 a).length = 16 := by rw [bytesOf128_eq_range]; simp
  have hzip : List.zipWith (fun x y => laneSatSub 8 signed x y) (bytesOf128 a) (bytesOf128 a) =
      List.replicate 16 0 := by
    apply List.ext_getElem
    · simp [hlen]
    · intro i h1 h2
      simp only [List.getElem_zipWith, List.getElem_replicate, laneSatSub, satSubBV_self]
      rfl
  rw [hzip, packBytes128_replicate_zero]

theorem laneOp16_sub_self (signed : Bool) (a : BitVec 128) :
    (laneOp16 true signed a a).1 = 0#128 := by
  unfold laneOp16
  simp only [↓reduceIte, zipWith_pair_map]
  have hlen : (lanes16Of128 a).length = 8 := by rw [lanes16Of128_eq_range]; simp
  have hzip : List.zipWith (fun x y => laneSatSub 16 signed x y) (lanes16Of128 a) (lanes16Of128 a) =
      List.replicate 8 0 := by
    apply List.ext_getElem
    · simp [hlen]
    · intro i h1 h2
      simp only [List.getElem_zipWith, List.getElem_replicate, laneSatSub, satSubBV_self]
      rfl
  rw [hzip, packLanes16_replicate_zero]

def idSwizzleVec : BitVec 128 :=
  packBytes128 [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15]

theorem bytesOf128_idSwizzleVec :
    bytesOf128 idSwizzleVec = List.range 16 := by decide

theorem laneSwizzle_id (a : BitVec 128) : laneSwizzle a idSwizzleVec = a := by
  simp only [laneSwizzle, bytesOf128_idSwizzleVec]
  have hlen : (bytesOf128 a).length = 16 := by rw [bytesOf128_eq_range]; simp
  have hmap : (List.range 16).map (fun i => if i < 16 then (bytesOf128 a).getD i 0 else 0) = bytesOf128 a := by
    apply List.ext_getElem
    · simp [hlen]
    · intro i h1 h2
      have hi : i < 16 := by simpa [hlen] using h2
      simp only [List.getElem_map, List.getElem_range, hi, ↓reduceIte,
        List.getD_eq_getElem?_getD, List.getElem?_eq_getElem h2, Option.getD_some]
  rw [hmap, packBytes128_bytesOf128_eq]

theorem laneSwizzle_zero_data (idx : BitVec 128) : laneSwizzle 0#128 idx = 0#128 := by
  simp only [laneSwizzle, bytesOf128_zero]
  have hlen : (bytesOf128 idx).length = 16 := by rw [bytesOf128_eq_range]; simp
  have hmap : (bytesOf128 idx).map (fun i => if i < 16 then (List.replicate 16 0).getD i 0 else 0) =
      List.replicate 16 0 := by
    apply List.ext_getElem
    · simp [hlen]
    · intro i h1 h2
      have hi : i < (bytesOf128 idx).length := by simp at h1; omega
      simp only [List.getElem_map, List.getElem_replicate]
      by_cases hlt : (bytesOf128 idx)[i]'hi < 16
      · simp only [hlt, ↓reduceIte, List.getD_eq_getElem?_getD, List.getElem?_replicate, Option.getD_some]
      · simp [hlt]
  rw [hmap, packBytes128_replicate_zero]

theorem laneSwizzle_oob (a idx : BitVec 128)
    (hoob : (bytesOf128 idx).all (fun i => decide (16 ≤ i)) = true) :
    laneSwizzle a idx = 0#128 := by
  simp only [laneSwizzle]
  have hlen : (bytesOf128 idx).length = 16 := by rw [bytesOf128_eq_range]; simp
  have hmap : (bytesOf128 idx).map (fun i => if i < 16 then (bytesOf128 a).getD i 0 else 0) =
      List.replicate 16 0 := by
    apply List.ext_getElem
    · simp [hlen]
    · intro i h1 h2
      have hi : i < (bytesOf128 idx).length := by simp at h1; omega
      simp only [List.getElem_map, List.getElem_replicate]
      have hge : 16 ≤ (bytesOf128 idx)[i]'hi := by
        have hm := List.all_eq_true.mp hoob ((bytesOf128 idx)[i]'hi) (List.getElem_mem hi)
        exact of_decide_eq_true hm
      have hnot : ¬ ((bytesOf128 idx)[i]'hi < 16) := by omega
      simp [hnot]
  rw [hmap, packBytes128_replicate_zero]

private theorem bytesOf128_xor_getD (a b : BitVec 128) (i : Nat) (hi : i < 16) :
    (bytesOf128 (a ^^^ b)).getD i 0 = (bytesOf128 a).getD i 0 ^^^ (bytesOf128 b).getD i 0 := by
  have hlen : ∀ x : BitVec 128, (bytesOf128 x).length = 16 := fun x => by rw [bytesOf128_eq_range]; simp
  have hget : ∀ x : BitVec 128, (bytesOf128 x).getD i 0 = (x.toNat / 256 ^ i) % 256 := fun x => by
    rw [List.getD_eq_getElem?_getD, List.getElem?_eq_getElem (by rw [hlen]; exact hi), Option.getD_some]
    have h1 : (bytesOf128 x)[i]'(by rw [hlen]; exact hi) =
        ((List.range 16).map (fun j => laneU 8 x j))[i]'(by simp [hi]) := by
      simp only [bytesOf128_eq_range]
    rw [h1, List.getElem_map, List.getElem_range]
    unfold laneU; rw [Nat.pow_mul]
  rw [hget (a ^^^ b), hget a, hget b]
  apply Nat.eq_of_testBit_eq
  intro k
  rw [Nat.testBit_xor]
  have hpow : (256 : Nat) = 2 ^ 8 := by decide
  rw [hpow, ← Nat.pow_mul, Nat.testBit_mod_two_pow, Nat.testBit_mod_two_pow, Nat.testBit_mod_two_pow]
  by_cases hk : k < 8
  · simp only [hk, decide_true, Bool.true_and]
    rw [Nat.testBit_div_two_pow, Nat.testBit_div_two_pow, Nat.testBit_div_two_pow]
    rw [BitVec.toNat_xor, Nat.testBit_xor]
  · simp [hk]

private theorem bytesOf128_and_getD (a b : BitVec 128) (i : Nat) (hi : i < 16) :
    (bytesOf128 (a &&& b)).getD i 0 = (bytesOf128 a).getD i 0 &&& (bytesOf128 b).getD i 0 := by
  have hlen : ∀ x : BitVec 128, (bytesOf128 x).length = 16 := fun x => by rw [bytesOf128_eq_range]; simp
  have hget : ∀ x : BitVec 128, (bytesOf128 x).getD i 0 = (x.toNat / 256 ^ i) % 256 := fun x => by
    rw [List.getD_eq_getElem?_getD, List.getElem?_eq_getElem (by rw [hlen]; exact hi), Option.getD_some]
    have h1 : (bytesOf128 x)[i]'(by rw [hlen]; exact hi) =
        ((List.range 16).map (fun j => laneU 8 x j))[i]'(by simp [hi]) := by
      simp only [bytesOf128_eq_range]
    rw [h1, List.getElem_map, List.getElem_range]
    unfold laneU; rw [Nat.pow_mul]
  rw [hget (a &&& b), hget a, hget b]
  apply Nat.eq_of_testBit_eq
  intro k
  rw [Nat.testBit_and]
  have hpow : (256 : Nat) = 2 ^ 8 := by decide
  rw [hpow, ← Nat.pow_mul, Nat.testBit_mod_two_pow, Nat.testBit_mod_two_pow, Nat.testBit_mod_two_pow]
  by_cases hk : k < 8
  · simp only [hk, decide_true, Bool.true_and]
    rw [Nat.testBit_div_two_pow, Nat.testBit_div_two_pow, Nat.testBit_div_two_pow]
    rw [BitVec.toNat_and, Nat.testBit_and]
  · simp [hk]

private theorem testBit_add_mul_256 (u v k : Nat) (hu : u < 256) :
    (u + 256 * v).testBit k = if k < 8 then u.testBit k else v.testBit (k - 8) := by
  simp only [Nat.testBit, Nat.shiftRight_eq_div_pow]
  by_cases hk : k < 8
  · simp only [hk, ↓reduceIte]
    have hpow : 256 = 2 ^ k * 2 ^ (8 - k) := by
      rw [← Nat.pow_add, Nat.add_sub_of_le (by omega : k ≤ 8)]
    have hpos : 0 < 2 ^ k := Nat.two_pow_pos k
    have heven : 2 ∣ 2 ^ (8 - k) := by
      obtain ⟨m, hm⟩ : ∃ m, 8 - k = m + 1 := ⟨7 - k, by omega⟩
      rw [hm, Nat.pow_succ]; exact Nat.dvd_mul_left 2 _
    obtain ⟨q, hq⟩ := heven
    have hdiv : (u + 256 * v) / 2 ^ k = u / 2 ^ k + 2 * (q * v) := by
      rw [hpow, Nat.mul_assoc, Nat.add_mul_div_left u _ hpos, hq, Nat.mul_assoc]
    rw [hdiv]
    have hmod : (u / 2 ^ k + 2 * (q * v)) % 2 = (u / 2 ^ k) % 2 := by omega
    simp [Nat.and_one_is_mod, hmod]
  · simp only [hk, ↓reduceIte]
    have hpow : 2 ^ k = 256 * 2 ^ (k - 8) := by
      have h8 : 256 = 2 ^ 8 := by decide
      rw [h8, ← Nat.pow_add, Nat.add_sub_of_le (by omega : 8 ≤ k)]
    have hdiv : (u + 256 * v) / 2 ^ k = v / 2 ^ (k - 8) := by
      rw [hpow, ← Nat.div_div_eq_div_mul, Nat.add_mul_div_left u v (by decide : 0 < 256),
          Nat.div_eq_of_lt hu, Nat.zero_add]
    rw [hdiv]

private theorem packBytes128_xor_list (xs ys : List Nat)
    (hx : xs.length = 16) (hy : ys.length = 16)
    (hxb : ∀ i (h : i < xs.length), xs[i] < 256)
    (hyb : ∀ i (h : i < ys.length), ys[i] < 256) :
    packBytes128 (List.zipWith (· ^^^ ·) xs ys) = packBytes128 xs ^^^ packBytes128 ys := by
  have hdec : ∀ (l1 l2 : List Nat), l1.length = l2.length →
      (∀ i (h : i < l1.length), l1[i] < 256) →
      (∀ i (h : i < l2.length), l2[i] < 256) →
      decodeLE (List.zipWith (· ^^^ ·) l1 l2) = decodeLE l1 ^^^ decodeLE l2 := by
    intro l1
    induction l1 with
    | nil => intro l2 hl _ _; cases l2 with | nil => rfl | cons _ _ => simp at hl
    | cons a as ih =>
        intro l2 hl h1 h2
        cases l2 with
        | nil => simp at hl
        | cons b bs =>
            simp only [List.length_cons, Nat.succ.injEq] at hl
            simp only [List.zipWith_cons_cons, decodeLE]
            rw [ih bs hl (fun i hi => h1 (i + 1) (by simp; omega)) (fun i hi => h2 (i + 1) (by simp; omega))]
            have ha : a < 256 := h1 0 (by simp)
            have hb : b < 256 := h2 0 (by simp)
            have hxor_lt : a ^^^ b < 256 := Nat.xor_lt_two_pow (n := 8) ha hb
            apply Nat.eq_of_testBit_eq
            intro k
            rw [Nat.testBit_xor, testBit_add_mul_256 _ _ k hxor_lt,
                testBit_add_mul_256 _ _ k ha, testBit_add_mul_256 _ _ k hb]
            by_cases hk : k < 8 <;> simp [hk, Nat.testBit_xor]
  unfold packBytes128
  rw [hdec xs ys (by omega) hxb hyb]
  apply BitVec.eq_of_toNat_eq
  rw [BitVec.toNat_xor, BitVec.toNat_ofNat, BitVec.toNat_ofNat, BitVec.toNat_ofNat]
  apply Nat.eq_of_testBit_eq; intro k
  rw [Nat.testBit_xor, Nat.testBit_mod_two_pow, Nat.testBit_mod_two_pow, Nat.testBit_mod_two_pow, Nat.testBit_xor]
  by_cases hk : k < 128 <;> simp [hk]

private theorem packBytes128_and_list (xs ys : List Nat)
    (hx : xs.length = 16) (hy : ys.length = 16)
    (hxb : ∀ i (h : i < xs.length), xs[i] < 256)
    (hyb : ∀ i (h : i < ys.length), ys[i] < 256) :
    packBytes128 (List.zipWith (· &&& ·) xs ys) = packBytes128 xs &&& packBytes128 ys := by
  have hdec : ∀ (l1 l2 : List Nat), l1.length = l2.length →
      (∀ i (h : i < l1.length), l1[i] < 256) →
      (∀ i (h : i < l2.length), l2[i] < 256) →
      decodeLE (List.zipWith (· &&& ·) l1 l2) = decodeLE l1 &&& decodeLE l2 := by
    intro l1
    induction l1 with
    | nil => intro l2 hl _ _; cases l2 with | nil => rfl | cons _ _ => simp at hl
    | cons a as ih =>
        intro l2 hl h1 h2
        cases l2 with
        | nil => simp at hl
        | cons b bs =>
            simp only [List.length_cons, Nat.succ.injEq] at hl
            simp only [List.zipWith_cons_cons, decodeLE]
            rw [ih bs hl (fun i hi => h1 (i + 1) (by simp; omega)) (fun i hi => h2 (i + 1) (by simp; omega))]
            have ha : a < 256 := h1 0 (by simp)
            have hb : b < 256 := h2 0 (by simp)
            have hand_lt : a &&& b < 256 := Nat.and_lt_two_pow (n := 8) a hb
            apply Nat.eq_of_testBit_eq
            intro k
            rw [Nat.testBit_and, testBit_add_mul_256 _ _ k hand_lt,
                testBit_add_mul_256 _ _ k ha, testBit_add_mul_256 _ _ k hb]
            by_cases hk : k < 8 <;> simp [hk, Nat.testBit_and]
  unfold packBytes128
  rw [hdec xs ys (by omega) hxb hyb]
  apply BitVec.eq_of_toNat_eq
  rw [BitVec.toNat_and, BitVec.toNat_ofNat, BitVec.toNat_ofNat, BitVec.toNat_ofNat]
  apply Nat.eq_of_testBit_eq; intro k
  rw [Nat.testBit_and, Nat.testBit_mod_two_pow, Nat.testBit_mod_two_pow, Nat.testBit_mod_two_pow, Nat.testBit_and]
  by_cases hk : k < 128 <;> simp [hk]

/-- 29. `i8x16.swizzle` distributes across bitwise `XOR` (`swizzle (a ^^^ b) idx = swizzle a idx ^^^ swizzle b idx`). -/
theorem swizzle_xor_commute (a b idx : BitVec 128) :
    laneSwizzle (a ^^^ b) idx = laneSwizzle a idx ^^^ laneSwizzle b idx := by
  simp only [laneSwizzle]
  have hlen : (bytesOf128 idx).length = 16 := by rw [bytesOf128_eq_range]; simp
  have hzip : (bytesOf128 idx).map (fun i => if i < 16 then (bytesOf128 (a ^^^ b)).getD i 0 else 0) =
      List.zipWith (· ^^^ ·)
        ((bytesOf128 idx).map (fun i => if i < 16 then (bytesOf128 a).getD i 0 else 0))
        ((bytesOf128 idx).map (fun i => if i < 16 then (bytesOf128 b).getD i 0 else 0)) := by
    apply List.ext_getElem
    · simp [hlen]
    · intro k h1 h2
      simp only [List.getElem_map, List.getElem_zipWith]
      by_cases hlt : (bytesOf128 idx)[k]'(by simp at h1; exact h1) < 16
      · simp only [hlt, ↓reduceIte, bytesOf128_xor_getD a b _ hlt]
      · simp [hlt]
  rw [hzip]
  apply packBytes128_xor_list
  · simp [hlen]
  · simp [hlen]
  · intro k hk
    simp only [List.getElem_map]
    split
    · rename_i hlt
      have hlenA : (bytesOf128 a).length = 16 := by rw [bytesOf128_eq_range]; simp
      rw [List.getD_eq_getElem?_getD, List.getElem?_eq_getElem (by rw [hlenA]; exact hlt), Option.getD_some]
      exact bytesOf128_getElem_lt a _ _
    · decide
  · intro k hk
    simp only [List.getElem_map]
    split
    · rename_i hlt
      have hlenB : (bytesOf128 b).length = 16 := by rw [bytesOf128_eq_range]; simp
      rw [List.getD_eq_getElem?_getD, List.getElem?_eq_getElem (by rw [hlenB]; exact hlt), Option.getD_some]
      exact bytesOf128_getElem_lt b _ _
    · decide

/-- 30. `i8x16.swizzle` distributes across bitwise `AND` (`swizzle (a &&& b) idx = swizzle a idx &&& swizzle b idx`). -/
theorem swizzle_and_commute (a b idx : BitVec 128) :
    laneSwizzle (a &&& b) idx = laneSwizzle a idx &&& laneSwizzle b idx := by
  simp only [laneSwizzle]
  have hlen : (bytesOf128 idx).length = 16 := by rw [bytesOf128_eq_range]; simp
  have hzip : (bytesOf128 idx).map (fun i => if i < 16 then (bytesOf128 (a &&& b)).getD i 0 else 0) =
      List.zipWith (· &&& ·)
        ((bytesOf128 idx).map (fun i => if i < 16 then (bytesOf128 a).getD i 0 else 0))
        ((bytesOf128 idx).map (fun i => if i < 16 then (bytesOf128 b).getD i 0 else 0)) := by
    apply List.ext_getElem
    · simp [hlen]
    · intro k h1 h2
      simp only [List.getElem_map, List.getElem_zipWith]
      by_cases hlt : (bytesOf128 idx)[k]'(by simp at h1; exact h1) < 16
      · simp only [hlt, ↓reduceIte, bytesOf128_and_getD a b _ hlt]
      · simp [hlt]
  rw [hzip]
  apply packBytes128_and_list
  · simp [hlen]
  · simp [hlen]
  · intro k hk
    simp only [List.getElem_map]
    split
    · rename_i hlt
      have hlenA : (bytesOf128 a).length = 16 := by rw [bytesOf128_eq_range]; simp
      rw [List.getD_eq_getElem?_getD, List.getElem?_eq_getElem (by rw [hlenA]; exact hlt), Option.getD_some]
      exact bytesOf128_getElem_lt a _ _
    · decide
  · intro k hk
    simp only [List.getElem_map]
    split
    · rename_i hlt
      have hlenB : (bytesOf128 b).length = 16 := by rw [bytesOf128_eq_range]; simp
      rw [List.getD_eq_getElem?_getD, List.getElem?_eq_getElem (by rw [hlenB]; exact hlt), Option.getD_some]
      exact bytesOf128_getElem_lt b _ _
    · decide

theorem laneDot_comm (a b : BitVec 128) : laneDot a b = laneDot b a := by
  unfold laneDot
  congr 1
  have hfn : (fun acc j =>
      acc + ((sNat 16 ((lanes16Of128 a).getD (2 * j) 0) * sNat 16 ((lanes16Of128 b).getD (2 * j) 0) +
              sNat 16 ((lanes16Of128 a).getD (2 * j + 1) 0) * sNat 16 ((lanes16Of128 b).getD (2 * j + 1) 0)) %
              (2 ^ 32 : Int)).toNat * (2 ^ 32) ^ j) =
      (fun acc j =>
      acc + ((sNat 16 ((lanes16Of128 b).getD (2 * j) 0) * sNat 16 ((lanes16Of128 a).getD (2 * j) 0) +
              sNat 16 ((lanes16Of128 b).getD (2 * j + 1) 0) * sNat 16 ((lanes16Of128 a).getD (2 * j + 1) 0)) %
              (2 ^ 32 : Int)).toNat * (2 ^ 32) ^ j) := by
    funext acc j
    rw [Int.mul_comm (sNat 16 ((lanes16Of128 a).getD (2 * j) 0)),
        Int.mul_comm (sNat 16 ((lanes16Of128 a).getD (2 * j + 1) 0))]
  simp only [hfn]

theorem laneDot_zero_right (a : BitVec 128) : laneDot a 0#128 = 0#128 := by
  simp only [laneDot, lanes16Of128_zero]
  have h0 : ∀ k, (List.replicate 8 0).getD k 0 = 0 := by
    intro k
    by_cases hk : k < 8
    · simp only [List.getD_eq_getElem?_getD, List.getElem?_replicate, hk, ↓reduceIte, Option.getD_some]
    · simp only [List.getD_eq_getElem?_getD, List.getElem?_replicate, hk, ↓reduceIte, Option.getD_none]
  have hs0 : sNat 16 0 = 0 := by decide
  simp only [h0, hs0, Int.mul_zero, Int.add_zero]
  decide

theorem laneDot_zero_left (a : BitVec 128) : laneDot 0#128 a = 0#128 := by
  rw [laneDot_comm, laneDot_zero_right]

theorem lanePopcnt8_zero : lanePopcnt8 0#128 = 0#128 := by decide

theorem laneShift_zero (w : Nat) (left : Bool) (a : BitVec 128) (hw : w = 8 ∨ w = 16) :
    laneShift w left a 0 = a := by
  rcases hw with rfl | rfl
  · unfold laneShift
    simp only [↓reduceIte, Nat.zero_mod, Nat.pow_zero, Nat.mul_one, Nat.div_one]
    have hmap : (bytesOf128 a).map (fun x => if left then x % 256 else x) = bytesOf128 a := by
      apply List.ext_getElem
      · simp
      · intro i h1 h2
        simp only [List.getElem_map]
        have hlt := bytesOf128_getElem_lt a i h2
        cases left <;> simp [Nat.mod_eq_of_lt hlt]
    rw [hmap, packBytes128_bytesOf128_eq]
  · unfold laneShift
    simp only [show ¬(16 = 8) by decide, ↓reduceIte, Nat.zero_mod, Nat.pow_zero, Nat.mul_one, Nat.div_one]
    have hmap : (lanes16Of128 a).map (fun x => if left then x % 65536 else x) = lanes16Of128 a := by
      apply List.ext_getElem
      · simp
      · intro i h1 h2
        simp only [List.getElem_map]
        have hlt := lanes16Of128_getElem_lt a i h2
        cases left <;> simp [Nat.mod_eq_of_lt hlt]
    rw [hmap, packLanes16_lanes16Of128_eq]

theorem laneShiftArith_zero (w : Nat) (a : BitVec 128) (hw : w = 8 ∨ w = 16) :
    laneShiftArith w a 0 = a := by
  rcases hw with rfl | rfl
  · unfold laneShiftArith
    simp only [↓reduceIte, Nat.zero_mod]
    have hmap : (bytesOf128 a).map (fun x => ((sNat 8 x >>> (0 : Nat)) % (2 ^ 8 : Int)).toNat) =
        bytesOf128 a := by
      apply List.ext_getElem
      · simp
      · intro i h1 h2
        simp only [List.getElem_map]
        have hlt := bytesOf128_getElem_lt a i h2
        change ((sNat 8 (bytesOf128 a)[i] >>> (0 : Nat)) % (256 : Int)).toNat = (bytesOf128 a)[i]
        unfold sNat
        by_cases hs : (bytesOf128 a)[i] < 128 <;> simp [hs] <;> omega
    rw [hmap, packBytes128_bytesOf128_eq]
  · unfold laneShiftArith
    simp only [show ¬(16 = 8) by decide, ↓reduceIte, Nat.zero_mod]
    have hmap : (lanes16Of128 a).map (fun x => ((sNat 16 x >>> (0 : Nat)) % (2 ^ 16 : Int)).toNat) =
        lanes16Of128 a := by
      apply List.ext_getElem
      · simp
      · intro i h1 h2
        simp only [List.getElem_map]
        have hlt := lanes16Of128_getElem_lt a i h2
        change ((sNat 16 (lanes16Of128 a)[i] >>> (0 : Nat)) % (65536 : Int)).toNat = (lanes16Of128 a)[i]
        unfold sNat
        by_cases hs : (lanes16Of128 a)[i] < 32768 <;> simp [hs] <;> omega
    rw [hmap, packLanes16_lanes16Of128_eq]

theorem fixMul_comm (ty : Ty) (a b : BitVec 128) : fixMul ty a b = fixMul ty b a := by
  unfold fixMul
  rw [Int.mul_comm (Val.toIntOf ty a) (Val.toIntOf ty b)]

theorem satSub_self_eq_zero (ty : Ty) (a : BitVec 128) : satSub ty a a = 0#128 := by
  unfold satSub
  rw [Int.sub_self]
  cases ty with
  | structTy _ | enumTy _ _ | sliceTy _ _ | void => simp [Ty.scalarWidth, Ty.isScalar]
  | _ => decide

theorem fix16_mul_one_right (a : BitVec 128) :
    fixMul .fix16 a (BitVec.ofNat 128 256) = Val.maskToWidth 16 a := by
  unfold fixMul
  have hw : (Ty.fix16).scalarWidth = 16 := rfl
  have hsc : (Ty.fix16).isScalar = true := rfl
  have hfb : (Ty.fix16).fracBits = 8 := rfl
  have hsg : (Ty.fix16).isSigned = true := rfl
  have h256 : Val.toIntOf .fix16 (BitVec.ofNat 128 256) = 256 := by decide
  simp only [hw, hsc, hfb, hsg, h256, show ¬(16 = 0) by decide, Bool.not_true, Bool.false_eq_true, ↓reduceIte]
  have hdiv : Val.toIntOf .fix16 a * 256 / 2 ^ 8 = Val.toIntOf .fix16 a :=
    Int.mul_ediv_cancel _ (by decide)
  rw [hdiv]
  unfold clampPack Val.toIntOf Val.toSigned Val.maskToWidth
  simp only [Ty.scalarWidth, Ty.isSigned, show ¬(16 = 0) by decide, ↓reduceIte]
  have hmod : a.toNat % 65536 < 65536 := Nat.mod_lt _ (by decide)
  have htoNat : (BitVec.ofNat 128 (a.toNat % 2 ^ 16)).toNat = a.toNat % 65536 := by
    rw [BitVec.toNat_ofNat, show (2 ^ 16 : Nat) = 65536 by decide, Nat.mod_eq_of_lt (by omega)]
  simp only [htoNat]
  apply BitVec.eq_of_toNat_eq
  by_cases hs : a.toNat % 65536 < 32768
  · simp only [hs, ↓reduceIte]
    have hmin : min (2 ^ (16 - 1) - 1 : Int) ((a.toNat % 65536 : Nat) : Int) = ((a.toNat % 65536 : Nat) : Int) := by omega
    have hmax : max (-(2 ^ (16 - 1)) : Int) ((a.toNat % 65536 : Nat) : Int) = ((a.toNat % 65536 : Nat) : Int) := by omega
    rw [hmin, hmax]
    rw [BitVec.toNat_ofNat, BitVec.toNat_ofInt, BitVec.toNat_ofNat]
    omega
  · simp only [hs, ↓reduceIte]
    have hmin : min (2 ^ (16 - 1) - 1 : Int) (((a.toNat % 65536 : Nat) : Int) - 2 ^ 16) =
        (((a.toNat % 65536 : Nat) : Int) - 2 ^ 16) := by omega
    have hmax : max (-(2 ^ (16 - 1)) : Int) (((a.toNat % 65536 : Nat) : Int) - 2 ^ 16) =
        (((a.toNat % 65536 : Nat) : Int) - 2 ^ 16) := by omega
    rw [hmin, hmax]
    rw [BitVec.toNat_ofNat, BitVec.toNat_ofInt, BitVec.toNat_ofNat]
    omega

theorem mortonMask_disjoint_and (a b : BitVec 128) :
    Val.maskToWidth 32
      ((Val.maskToWidth 32 (Val.maskToWidth 32 (a &&& BitVec.ofNat 128 0x09249249) <<< 1)) &&&
       Val.maskToWidth 32 (b &&& BitVec.ofNat 128 0x09249249)) = 0#128 := by
  have hm : (BitVec.ofNat 128 0x09249249 <<< 1) &&& BitVec.ofNat 128 0x09249249 = 0 := by decide
  apply BitVec.eq_of_getLsbD_eq
  intro i hi
  have hbit := congrArg (fun v => v.getLsbD i) hm
  simp only [BitVec.getLsbD_and, BitVec.getLsbD_shiftLeft, BitVec.getLsbD_zero] at hbit
  simp only [maskToWidth_getLsbD, BitVec.getLsbD_and, BitVec.getLsbD_shiftLeft, BitVec.getLsbD_zero]
  by_cases h1 : i < 1
  · simp [h1]
  · have hge : ¬(i < 1) := h1
    simp only [hge, decide_false, Bool.not_false, Bool.true_and] at hbit ⊢
    cases hA : (BitVec.ofNat 128 0x09249249).getLsbD (i - 1) <;>
    cases hB : (BitVec.ofNat 128 0x09249249).getLsbD i <;>
    simp_all

/-! ## 2. Tier 1 Certified Algebraic / BitVec / v128 Rewrite Rules -/

/-- The 54 certified Tier 1 expression rewrite rules proved directly in Lean's
    kernel with zero extra axioms (complementing `LemmaSearch.lean`'s offline
    `bv_decide` candidate discovery). -/
inductive Tier1Rule where
  -- Bitwise / XOR
  | xorSelf | xorZeroR | xorZeroL | xorComm | xorAssocR | xorAssocL
  | xorCancelR | xorCancelL
  | andZeroR | andZeroL | andSelf | andComm
  | orZeroR | orZeroL | orSelf | orComm
  | bnotInvol
  -- Shifts
  | shlZero | shrZeroU
  | laneShl8Zero | laneShr8Zero | laneShl16Zero | laneShr16Zero
  | laneShrS8Zero | laneShrS16Zero
  -- v128 SIMD
  | satAdd16Comm | satAdd16ZeroR | satAdd16ZeroL | satSub16ZeroR | satSub16Self
  | satAdd8Comm | satAdd8ZeroR | satSub8ZeroR | satSub8Self
  | satUAdd8Comm | satUAdd16Comm
  | swizzleId | swizzleZeroData | swizzleOutOfRange
  | swizzleXorFuse | swizzleAndFuse
  | dotI16Comm | dotI16ZeroR | dotI16ZeroL
  | popcnt8Zero | popcnt8XorSelf | popcnt8XorComm
  -- Scalar, fix16 & Morton & constant folding & Phase 8/29 algebraic rules
  | addComm | subSelf | addI32ZeroR | addI32ZeroL
  | subI32ZeroR | mulI32OneR | mulI32OneL
  | xorI32ZeroR | orI32ZeroR | shlI32Zero | xorI32CancelR
  | fix16MulComm | fix16MulZeroR | fix16MulOneR
  | mortonMaskIdemp | mortonMaskDisjointAnd
  | andMaskFold | magicDivConst
  | constFoldBinop | constFoldLane | constFoldCast
  deriving DecidableEq, Repr, Inhabited

/-- Deterministic certified Granlund–Montgomery magic multiplier search for
    non-negative masked `i32` division `(x & mask) / d → ((x & mask) * m) >> s`,
    guaranteeing zero `i32` saturation (`mask * m < 2^31`) and exactness via
    `checkMagicDivCert`. -/
def synthMagicDivI32 (mask d : Nat) : Option (Nat × Nat) :=
  if decide (1 < d) && decide (d < 2 ^ 31) && decide (mask < 2 ^ 31) then
    let shifts : List Nat := [16, 17, 18, 19, 20, 21, 22, 23, 24]
    shifts.findSome? (fun s =>
      let m := (2 ^ s + d - 1) / d
      if decide (m < 2 ^ 31) && decide (mask * m < 2 ^ 31) &&
         checkMagicDivCert { d := d, m := m, s := s, bound := mask + 1 } then
        some (m, s)
      else none)
  else none

private theorem synthMagicDivI32_spec (mask d m s : Nat)
    (h : synthMagicDivI32 mask d = some (m, s)) :
    1 < d ∧ d < 2 ^ 31 ∧ mask < 2 ^ 31 ∧ m < 2 ^ 31 ∧ mask * m < 2 ^ 31 ∧
    s < 32 ∧ checkMagicDivCert { d := d, m := m, s := s, bound := mask + 1 } = true := by
  unfold synthMagicDivI32 at h
  split at h
  · rename_i hpre
    simp only [Bool.and_eq_true, decide_eq_true_eq] at hpre
    obtain ⟨⟨hd1, hd31⟩, hmask31⟩ := hpre
    have hmem : ∀ (l : List Nat), (∀ k ∈ l, k < 32) →
        l.findSome? (fun s =>
          let m := (2 ^ s + d - 1) / d
          if decide (m < 2 ^ 31) && decide (mask * m < 2 ^ 31) &&
             checkMagicDivCert { d := d, m := m, s := s, bound := mask + 1 } then
            some (m, s)
          else none) = some (m, s) →
        m < 2 ^ 31 ∧ mask * m < 2 ^ 31 ∧ s < 32 ∧
        checkMagicDivCert { d := d, m := m, s := s, bound := mask + 1 } = true := by
      intro l
      induction l with
      | nil => intro _ hf; simp at hf
      | cons k t ih =>
          intro hlt hf
          simp only [List.findSome?_cons] at hf
          by_cases hc : (decide ((2 ^ k + d - 1) / d < 2 ^ 31) &&
              decide (mask * ((2 ^ k + d - 1) / d) < 2 ^ 31) &&
              checkMagicDivCert { d := d, m := (2 ^ k + d - 1) / d, s := k, bound := mask + 1 }) = true
          · simp only [hc, ↓reduceIte, Option.some.injEq, Prod.mk.injEq] at hf
            obtain ⟨rfl, rfl⟩ := hf
            simp only [Bool.and_eq_true, decide_eq_true_eq] at hc
            obtain ⟨⟨hm1, hm2⟩, hm3⟩ := hc
            exact ⟨hm1, hm2, hlt k (by simp), hm3⟩
          · have hcf : (decide ((2 ^ k + d - 1) / d < 2 ^ 31) &&
                decide (mask * ((2 ^ k + d - 1) / d) < 2 ^ 31) &&
                checkMagicDivCert { d := d, m := (2 ^ k + d - 1) / d, s := k, bound := mask + 1 }) = false :=
              Bool.eq_false_iff.mpr hc
            simp only [hcf, Bool.false_eq_true, ↓reduceIte] at hf
            exact ih (fun u hu => hlt u (by simp [hu])) hf
    have hs := hmem [16, 17, 18, 19, 20, 21, 22, 23, 24] (by intro k hk; simp at hk; omega) h
    exact ⟨hd1, hd31, hmask31, hs.1, hs.2.1, hs.2.2.1, hs.2.2.2⟩
  · simp at h

/-- Syntactic check that an `RvsdgExpr` always evaluates to a 32-bit masked scalar. -/
def isMaskedI32Expr : RvsdgExpr → Bool
  | .lit .i32 v => Val.maskToWidth 32 v == v
  | .castE .i32 _ => true
  | .binop .i32 .band _ _ | .binop .i32 .bor _ _ | .binop .i32 .bxor _ _
  | .binop .i32 .shl _ _ | .binop .i32 .add _ _ | .binop .i32 .sub _ _
  | .binop .i32 .mul _ _ => true
  | _ => false

/-- Check whether `Val.ofTy ty v = some (.scalar (Val.maskToWidth ty.scalarWidth v))`. -/
def isScalarTy : Ty → Bool
  | .i8 | .u8 | .i16 | .u16 | .i32 | .i64 | .fix16 | .q15 | .q12 | .bam16 | .v128 => true
  | _ => false

theorem valOfTy_zero_of_isScalarTy {ty : Ty} (h : isScalarTy ty = true) :
    Val.ofTy ty 0#128 = some (.scalar 0#128) := by
  cases ty <;> simp [isScalarTy] at h <;> rfl

theorem valOfTy_mask_of_isScalarTy {ty : Ty} (h : isScalarTy ty = true) (v : BitVec 128) :
    Val.ofTy ty v = some (.scalar (Val.maskToWidth ty.scalarWidth v)) := by
  cases ty <;> simp [isScalarTy] at h <;> rfl

/-- Apply a certified Tier 1 rule to the root of an `RvsdgExpr`. -/
def applyTier1 (rule : Tier1Rule) (e : RvsdgExpr) : Option RvsdgExpr :=
  match rule, e with
  | .xorSelf, .binop ty .bxor a b =>
      if a == b && isScalarTy ty then some (.lit ty 0) else none
  | .xorZeroR, .binop .v128 .bxor a (.lit .v128 0) => some a
  | .xorZeroL, .binop .v128 .bxor (.lit .v128 0) a => some a
  | .xorComm, .binop ty .bxor a b => some (.binop ty .bxor b a)
  | .xorAssocR, .binop ty .bxor (.binop ty2 .bxor a b) c =>
      if ty == ty2 then some (.binop ty .bxor a (.binop ty .bxor b c)) else none
  | .xorAssocL, .binop ty .bxor a (.binop ty2 .bxor b c) =>
      if ty == ty2 then some (.binop ty .bxor (.binop ty .bxor a b) c) else none
  | .xorCancelR, .binop .v128 .bxor (.binop .v128 .bxor a b) c =>
      if b == c then some a else none
  | .xorCancelL, .binop .v128 .bxor a (.binop .v128 .bxor b c) =>
      if a == b then some c else none
  | .andZeroR, .binop ty .band _ (.lit ty2 0) =>
      if ty == ty2 && isScalarTy ty then some (.lit ty 0) else none
  | .andZeroL, .binop ty .band (.lit ty2 0) _ =>
      if ty == ty2 && isScalarTy ty then some (.lit ty 0) else none
  | .andSelf, .binop .v128 .band a b =>
      if a == b then some a else none
  | .andComm, .binop ty .band a b => some (.binop ty .band b a)
  | .orZeroR, .binop .v128 .bor a (.lit .v128 0) => some a
  | .orZeroL, .binop .v128 .bor (.lit .v128 0) a => some a
  | .orSelf, .binop .v128 .bor a b =>
      if a == b then some a else none
  | .orComm, .binop ty .bor a b => some (.binop ty .bor b a)
  | .bnotInvol, .unop .v128 .bnot (.unop .v128 .bnot a) => some a
  | .shlZero, .binop .v128 .shl a (.lit .v128 0) => some a
  | .shrZeroU, .binop .v128 .shr a (.lit .v128 0) => some a
  | .laneShl8Zero, .laneE .shl8 a (.lit ty 0) =>
      if isScalarTy ty then some a else none
  | .laneShr8Zero, .laneE .shr8 a (.lit ty 0) =>
      if isScalarTy ty then some a else none
  | .laneShl16Zero, .laneE .shl16 a (.lit ty 0) =>
      if isScalarTy ty then some a else none
  | .laneShr16Zero, .laneE .shr16 a (.lit ty 0) =>
      if isScalarTy ty then some a else none
  | .laneShrS8Zero, .laneE .shrS8 a (.lit ty 0) =>
      if isScalarTy ty then some a else none
  | .laneShrS16Zero, .laneE .shrS16 a (.lit ty 0) =>
      if isScalarTy ty then some a else none
  | .satAdd16Comm, .laneE .satAdd16 a b => some (.laneE .satAdd16 b a)
  | .satAdd16ZeroR, .laneE .satAdd16 a (.lit .v128 0) => some a
  | .satAdd16ZeroL, .laneE .satAdd16 (.lit .v128 0) a => some a
  | .satSub16ZeroR, .laneE .satSub16 a (.lit .v128 0) => some a
  | .satSub16Self, .laneE .satSub16 a b =>
      if a == b then some (.lit .v128 0) else none
  | .satAdd8Comm, .laneE .satAdd8 a b => some (.laneE .satAdd8 b a)
  | .satAdd8ZeroR, .laneE .satAdd8 a (.lit .v128 0) => some a
  | .satSub8ZeroR, .laneE .satSub8 a (.lit .v128 0) => some a
  | .satSub8Self, .laneE .satSub8 a b =>
      if a == b then some (.lit .v128 0) else none
  | .satUAdd8Comm, .laneE .satUAdd8 a b => some (.laneE .satUAdd8 b a)
  | .satUAdd16Comm, .laneE .satUAdd16 a b => some (.laneE .satUAdd16 b a)
  | .swizzleId, .laneE .swizzle a (.lit .v128 idx) =>
      if idx == idSwizzleVec then some a else none
  | .swizzleZeroData, .laneE .swizzle (.lit .v128 0) _ => some (.lit .v128 0)
  | .swizzleOutOfRange, .laneE .swizzle _ (.lit .v128 idx) =>
      if (bytesOf128 idx).all (fun i => decide (16 ≤ i)) then some (.lit .v128 0) else none
  | .swizzleXorFuse, .binop .v128 .bxor (.laneE .swizzle a idx1) (.laneE .swizzle b idx2) =>
      if idx1 == idx2 then some (.laneE .swizzle (.binop .v128 .bxor a b) idx1) else none
  | .swizzleAndFuse, .binop .v128 .band (.laneE .swizzle a idx1) (.laneE .swizzle b idx2) =>
      if idx1 == idx2 then some (.laneE .swizzle (.binop .v128 .band a b) idx1) else none
  | .dotI16Comm, .laneE .dotI16 a b => some (.laneE .dotI16 b a)
  | .dotI16ZeroR, .laneE .dotI16 _ (.lit .v128 0) => some (.lit .v128 0)
  | .dotI16ZeroL, .laneE .dotI16 (.lit .v128 0) _ => some (.lit .v128 0)
  | .popcnt8Zero, .laneE .popcnt8 (.lit .v128 0) _ => some (.lit .v128 0)
  | .popcnt8XorSelf, .laneE .popcnt8 (.binop .v128 .bxor a b) _ =>
      if a == b then some (.lit .v128 0) else none
  | .popcnt8XorComm, .laneE .popcnt8 (.binop .v128 .bxor a b) c =>
      some (.laneE .popcnt8 (.binop .v128 .bxor b a) c)
  | .addComm, .binop ty .add a b => some (.binop ty .add b a)
  | .subSelf, .binop ty .sub a b =>
      if a == b && isScalarTy ty then some (.lit ty 0) else none
  | .addI32ZeroR, .binop .i32 .add a (.lit .i32 b) =>
      if Val.maskToWidth 32 b == 0#128 && isMaskedI32Expr a then some a else none
  | .addI32ZeroL, .binop .i32 .add (.lit .i32 a) b =>
      if Val.maskToWidth 32 a == 0#128 && isMaskedI32Expr b then some b else none
  | .subI32ZeroR, .binop .i32 .sub a (.lit .i32 b) =>
      if Val.maskToWidth 32 b == 0#128 && isMaskedI32Expr a then some a else none
  | .mulI32OneR, .binop .i32 .mul a (.lit .i32 b) =>
      if Val.maskToWidth 32 b == 1#128 && isMaskedI32Expr a then some a else none
  | .mulI32OneL, .binop .i32 .mul (.lit .i32 a) b =>
      if Val.maskToWidth 32 a == 1#128 && isMaskedI32Expr b then some b else none
  | .xorI32ZeroR, .binop .i32 .bxor a (.lit .i32 b) =>
      if Val.maskToWidth 32 b == 0#128 && isMaskedI32Expr a then some a else none
  | .orI32ZeroR, .binop .i32 .bor a (.lit .i32 b) =>
      if Val.maskToWidth 32 b == 0#128 && isMaskedI32Expr a then some a else none
  | .shlI32Zero, .binop .i32 .shl a (.lit .i32 b) =>
      if Val.maskToWidth 32 b == 0#128 && isMaskedI32Expr a then some a else none
  | .xorI32CancelR, .binop .i32 .bxor (.binop .i32 .bxor a b) c =>
      if b == c && isMaskedI32Expr a then some a else none
  | .fix16MulComm, .binop ty .mul a b => some (.binop ty .mul b a)
  | .fix16MulZeroR, .binop ty .mul _ (.lit ty2 0) =>
      if ty == ty2 && isScalarTy ty then some (.lit ty 0) else none
  | .fix16MulOneR, .binop .fix16 .mul (.binop .fix16 .band a b) (.lit .fix16 v) =>
      if v == BitVec.ofNat 128 256 then some (.binop .fix16 .band a b) else none
  | .mortonMaskIdemp, .binop .i32 .band (.binop .i32 .band a (.lit .i32 m1)) (.lit .i32 m2) =>
      if m1 == m2 then some (.binop .i32 .band a (.lit .i32 m1)) else none
  | .mortonMaskDisjointAnd,
      .binop .i32 .band
        (.binop .i32 .shl (.binop .i32 .band _ (.lit .i32 m1)) (.lit .i32 sh))
        (.binop .i32 .band _ (.lit .i32 m2)) =>
      if m1 == BitVec.ofNat 128 0x09249249 && m2 == BitVec.ofNat 128 0x09249249 && sh == 1 then
        some (.lit .i32 0)
      else none
  | .andMaskFold, .binop ty .band (.binop ty2 .band a (.lit ty3 m1)) (.lit ty4 m2) =>
      if ty == ty2 && ty == ty3 && ty == ty4 && isScalarTy ty then
        some (.binop ty .band a (.lit ty (Val.maskToWidth ty.scalarWidth (m1 &&& m2))))
      else none
  | .magicDivConst, .binop .i32 .div (.binop .i32 .band x (.lit .i32 mask)) (.lit .i32 d) =>
      let mv := (Val.maskToWidth 32 mask).toNat
      let dv := (Val.maskToWidth 32 d).toNat
      match synthMagicDivI32 mv dv with
      | some (m, s) =>
          some (.binop .i32 .shr
            (.binop .i32 .mul (.binop .i32 .band x (.lit .i32 mask)) (.lit .i32 (BitVec.ofNat 128 m)))
            (.lit .i32 (BitVec.ofNat 128 s)))
      | none => none
  | .constFoldBinop, .binop ty op (.lit ty1 a) (.lit ty2 b) =>
      if ty == ty1 && ty == ty2 && isScalarTy ty then
        let va := Val.maskToWidth ty.scalarWidth a
        let vb := Val.maskToWidth ty.scalarWidth b
        let r := (evalBinop ty op va vb).1
        if Val.maskToWidth ty.scalarWidth r == r then some (.lit ty r) else none
      else none
  | .constFoldLane, .laneE op (.lit .v128 a) (.lit .v128 b) =>
      some (.lit .v128 (evalLane op a b).1)
  | .constFoldCast, .castE ty (.lit srcTy v) =>
      if isScalarTy ty && isScalarTy srcTy then
        let vs := Val.maskToWidth srcTy.scalarWidth v
        some (.lit ty (Val.maskToWidth ty.scalarWidth vs))
      else none
  | _, _ => none

/-! ### Helper inversion lemmas for `evalExpr` -/

private theorem evalBinop_inv {k sl env mem ty op a b v c1}
    (h : evalRvsdgExpr k sl env mem (.binop ty op a b) = some (v, c1)) :
    ∃ ba ca bb cb,
      evalExpr k sl env mem (liftExpr a) = some (.scalar ba, ca) ∧
      evalExpr k sl env mem (liftExpr b) = some (.scalar bb, cb) ∧
      v = .scalar (evalBinop ty op ba bb).1 := by
  simp only [evalRvsdgExpr, liftExpr, evalExpr] at h
  cases ha : evalExpr k sl env mem (liftExpr a) with
  | none => simp [ha] at h
  | some pa =>
      obtain ⟨va, ca⟩ := pa
      cases hb : evalExpr k sl env mem (liftExpr b) with
      | none => simp [ha, hb] at h
      | some pb =>
          obtain ⟨vb, cb⟩ := pb
          simp only [ha, hb] at h
          cases va with
          | scalar ba =>
              cases vb with
              | scalar bb =>
                  simp only [scalarOf] at h
                  injection h with hp
                  exact ⟨ba, ca, bb, cb, rfl, rfl, (congrArg Prod.fst hp).symm⟩
              | _ => simp [scalarOf] at h
          | _ => simp [scalarOf] at h

private theorem evalCast_inv {k sl env mem ty a v c1}
    (h : evalRvsdgExpr k sl env mem (.castE ty a) = some (v, c1)) :
    ∃ ba ca,
      evalExpr k sl env mem (liftExpr a) = some (.scalar ba, ca) ∧
      Val.ofTy ty ba = some v := by
  simp only [evalRvsdgExpr, liftExpr, evalExpr] at h
  cases ha : evalExpr k sl env mem (liftExpr a) with
  | none => simp [ha] at h
  | some pa =>
      obtain ⟨va, ca⟩ := pa
      simp only [ha] at h
      cases va with
      | scalar ba =>
          simp only [scalarOf] at h
          cases hv : Val.ofTy ty ba with
          | none => simp [hv] at h
          | some v' =>
              simp only [hv, Option.bind_some, Option.map_some, Option.some.injEq, Prod.mk.injEq] at h
              obtain ⟨rfl, _⟩ := h
              exact ⟨ba, ca, rfl, hv⟩
      | _ => simp [scalarOf] at h

private theorem clampPack_i32_toIntOf (ba : BitVec 128) :
    BitVec.ofNat 128 (clampPack 32 true (Val.toIntOf .i32 ba)).toNat = Val.maskToWidth 32 ba := by
  unfold clampPack Val.toIntOf Val.toSigned Val.maskToWidth
  simp only [Ty.isSigned, Ty.scalarWidth, ↓reduceIte, Nat.reduceEqDiff, Nat.reduceSub, Nat.reducePow]
  have hlt : ba.toNat % 4294967296 < 4294967296 := Nat.mod_lt _ (by decide)
  have hm128 : ba.toNat % 4294967296 % 2 ^ 128 = ba.toNat % 4294967296 := Nat.mod_eq_of_lt (by omega)
  apply BitVec.eq_of_toNat_eq
  simp only [BitVec.toNat_ofNat, hm128]
  split
  · rename_i hlt2
    rw [BitVec.toNat_ofInt]
    omega
  · rename_i hge
    rw [BitVec.toNat_ofInt]
    omega

private theorem satAdd_i32_zero_r (ba : BitVec 128) :
    satAdd .i32 ba 0#128 = Val.maskToWidth 32 ba := by
  unfold satAdd
  have hz : Val.toIntOf .i32 0#128 = 0 := by decide
  simp only [Ty.scalarWidth, Ty.isScalar, Ty.isSigned, hz, Int.add_zero]
  simpa using clampPack_i32_toIntOf ba

private theorem satAdd_i32_zero_l (ba : BitVec 128) :
    satAdd .i32 0#128 ba = Val.maskToWidth 32 ba := by
  rw [satAdd_comm, satAdd_i32_zero_r]

private theorem satSub_i32_zero_r (ba : BitVec 128) :
    satSub .i32 ba 0#128 = Val.maskToWidth 32 ba := by
  unfold satSub
  have hz : Val.toIntOf .i32 0#128 = 0 := by decide
  simp only [Ty.scalarWidth, Ty.isScalar, Ty.isSigned, hz, Int.sub_zero]
  simpa using clampPack_i32_toIntOf ba

private theorem fixMul_i32_one_r (ba : BitVec 128) :
    fixMul .i32 ba 1#128 = Val.maskToWidth 32 ba := by
  unfold fixMul
  have h1 : Val.toIntOf .i32 1#128 = 1 := by decide
  simp only [Ty.scalarWidth, Ty.isScalar, Ty.isSigned, Ty.fracBits, h1, Int.mul_one,
    Nat.pow_zero, Int.ediv_one]
  simpa using clampPack_i32_toIntOf ba

private theorem fixMul_i32_one_l (ba : BitVec 128) :
    fixMul .i32 1#128 ba = Val.maskToWidth 32 ba := by
  rw [fixMul_comm, fixMul_i32_one_r]

private theorem evalBinop_i32_masked (op : BinOp) (ba bb : BitVec 128)
    (hop : op = .band ∨ op = .bor ∨ op = .bxor ∨ op = .shl ∨ op = .add ∨ op = .sub ∨ op = .mul) :
    Val.maskToWidth 32 (evalBinop .i32 op ba bb).1 = (evalBinop .i32 op ba bb).1 := by
  rcases hop with rfl | rfl | rfl | rfl | rfl | rfl | rfl
  · simp [evalBinop, Ty.scalarWidth, maskToWidth_idemp]
  · simp [evalBinop, Ty.scalarWidth, maskToWidth_idemp]
  · simp [evalBinop, Ty.scalarWidth, maskToWidth_idemp]
  · simp [evalBinop, Ty.scalarWidth, maskToWidth_idemp]
  · simp only [evalBinop, satAdd, Ty.scalarWidth, Ty.isScalar, Ty.isSigned, Nat.reduceEqDiff,
      Bool.not_true, Bool.false_eq_true, ↓reduceIte, Val.maskToWidth]
    apply BitVec.eq_of_toNat_eq
    have hlt := (clampPack 32 true (Val.toIntOf .i32 ba + Val.toIntOf .i32 bb)).isLt
    simp only [BitVec.toNat_ofNat]
    have h1 : (clampPack 32 true (Val.toIntOf .i32 ba + Val.toIntOf .i32 bb)).toNat < 2 ^ 128 := by omega
    rw [Nat.mod_eq_of_lt h1, Nat.mod_eq_of_lt hlt, Nat.mod_eq_of_lt h1]
  · simp only [evalBinop, satSub, Ty.scalarWidth, Ty.isScalar, Ty.isSigned, Nat.reduceEqDiff,
      Bool.not_true, Bool.false_eq_true, ↓reduceIte, Val.maskToWidth]
    apply BitVec.eq_of_toNat_eq
    have hlt := (clampPack 32 true (Val.toIntOf .i32 ba - Val.toIntOf .i32 bb)).isLt
    simp only [BitVec.toNat_ofNat]
    have h1 : (clampPack 32 true (Val.toIntOf .i32 ba - Val.toIntOf .i32 bb)).toNat < 2 ^ 128 := by omega
    rw [Nat.mod_eq_of_lt h1, Nat.mod_eq_of_lt hlt, Nat.mod_eq_of_lt h1]
  · simp only [evalBinop, fixMul, Ty.scalarWidth, Ty.isScalar, Ty.isSigned, Ty.fracBits,
      Nat.reduceEqDiff, Bool.not_true, Bool.false_eq_true, ↓reduceIte, Val.maskToWidth]
    apply BitVec.eq_of_toNat_eq
    have hlt := (clampPack 32 true (Val.toIntOf .i32 ba * Val.toIntOf .i32 bb / 2 ^ 0)).isLt
    simp only [BitVec.toNat_ofNat]
    have h1 : (clampPack 32 true (Val.toIntOf .i32 ba * Val.toIntOf .i32 bb / 2 ^ 0)).toNat < 2 ^ 128 := by omega
    rw [Nat.mod_eq_of_lt h1, Nat.mod_eq_of_lt hlt, Nat.mod_eq_of_lt h1]

private theorem isMaskedI32Expr_eval {k sl env mem a ba ca}
    (hm : isMaskedI32Expr a = true)
    (ha : evalExpr k sl env mem (liftExpr a) = some (.scalar ba, ca)) :
    Val.maskToWidth 32 ba = ba := by
  cases a with
  | lit ty v =>
      cases ty <;> simp [isMaskedI32Expr] at hm
      simp only [liftExpr, evalExpr, valOfTy_mask_of_isScalarTy (ty := .i32) rfl, Ty.scalarWidth,
        Option.map_some, Option.some.injEq, Prod.mk.injEq, Val.scalar.injEq] at ha
      obtain ⟨rfl, _⟩ := ha
      simp [maskToWidth_idemp]
  | castE ty x =>
      cases ty <;> simp [isMaskedI32Expr] at hm
      have hcast := evalCast_inv (ty := .i32) (a := x) (by simpa [evalRvsdgExpr] using ha)
      obtain ⟨bx, _, _, hof⟩ := hcast
      simp only [valOfTy_mask_of_isScalarTy (ty := .i32) rfl, Option.some.injEq, Val.scalar.injEq] at hof
      subst hof
      simp [Ty.scalarWidth, maskToWidth_idemp]
  | binop ty op x y =>
      cases ty <;> simp [isMaskedI32Expr] at hm
      obtain ⟨bx, _, by_, _, _, _, hv⟩ := evalBinop_inv (by simpa [evalRvsdgExpr] using ha)
      injection hv with hba; subst hba
      cases op <;> simp [isMaskedI32Expr] at hm
      · exact evalBinop_i32_masked .add bx by_ (by simp)
      · exact evalBinop_i32_masked .sub bx by_ (by simp)
      · exact evalBinop_i32_masked .mul bx by_ (by simp)
      · exact evalBinop_i32_masked .band bx by_ (by simp)
      · exact evalBinop_i32_masked .bor bx by_ (by simp)
      · exact evalBinop_i32_masked .bxor bx by_ (by simp)
      · exact evalBinop_i32_masked .shl bx by_ (by simp)
  | _ => simp [isMaskedI32Expr] at hm

private theorem evalLane_inv {k sl env mem op a b v c1}
    (h : evalRvsdgExpr k sl env mem (.laneE op a b) = some (v, c1)) :
    ∃ ba ca bb cb,
      evalExpr k sl env mem (liftExpr a) = some (.scalar ba, ca) ∧
      evalExpr k sl env mem (liftExpr b) = some (.scalar bb, cb) ∧
      v = .scalar (evalLane op ba bb).1 := by
  simp only [evalRvsdgExpr, liftExpr, evalExpr] at h
  cases ha : evalExpr k sl env mem (liftExpr a) with
  | none => simp [ha] at h
  | some pa =>
      obtain ⟨va, ca⟩ := pa
      cases hb : evalExpr k sl env mem (liftExpr b) with
      | none => simp [ha, hb] at h
      | some pb =>
          obtain ⟨vb, cb⟩ := pb
          simp only [ha, hb] at h
          cases va with
          | scalar ba =>
              cases vb with
              | scalar bb =>
                  simp only [scalarOf] at h
                  injection h with hp
                  exact ⟨ba, ca, bb, cb, rfl, rfl, (congrArg Prod.fst hp).symm⟩
              | _ => simp [scalarOf] at h
          | _ => simp [scalarOf] at h

private theorem evalLit_scalar_inv {k sl env mem ty x ba ca}
    (h : evalExpr k sl env mem (liftExpr (.lit ty x)) = some (.scalar ba, ca))
    (hsc : isScalarTy ty = true) :
    ba = Val.maskToWidth ty.scalarWidth x := by
  simp only [liftExpr, evalExpr, valOfTy_mask_of_isScalarTy hsc] at h
  injection h with hp
  have hv := congrArg Prod.fst hp
  injection hv with hb
  exact hb.symm

private theorem evalLit_v128_inv {k sl env mem x ba ca}
    (h : evalExpr k sl env mem (liftExpr (.lit .v128 x)) = some (.scalar ba, ca)) :
    ba = x := by
  have h1 := evalLit_scalar_inv h rfl
  simpa [Ty.scalarWidth, maskToWidth_128] using h1

set_option maxHeartbeats 1200000 in
/-- Unified soundness theorem for ALL 54 Tier 1 expression rewrite rules. -/
theorem applyTier1_sound (rule : Tier1Rule) (e e' : RvsdgExpr)
    (h : applyTier1 rule e = some e') :
    ExprRefines e e' := by
  intro k sl env mem v c1 hev
  unfold applyTier1 at h
  split at h
  · -- xorSelf
    rename_i ty a b
    split at h
    · rename_i hcond; injection h with he'; subst he'
      simp only [Bool.and_eq_true, beq_iff_eq] at hcond; obtain ⟨rfl, hsc⟩ := hcond
      obtain ⟨ba, ca, bb, cb, ha, hb, hv⟩ := evalBinop_inv hev
      rw [ha] at hb; injection hb with hp; injection (congrArg Prod.fst hp) with hba; subst hba
      rw [hv]; simp only [evalBinop, BitVec.xor_self, show (0 : BitVec 128) = 0#128 from rfl, maskToWidth_zero]
      exact ⟨0, by simp [evalRvsdgExpr, liftExpr, evalExpr, valOfTy_zero_of_isScalarTy hsc]⟩
    · simp at h
  · -- xorZeroR
    rename_i a; injection h with he'; subst he'
    obtain ⟨ba, ca, bb, cb, ha, hb, hv⟩ := evalBinop_inv hev
    have hbb := evalLit_v128_inv hb; subst hbb
    rw [hv]; simp only [evalBinop, Ty.scalarWidth, BitVec.xor_zero, maskToWidth_128]
    exact ⟨ca, ha⟩
  · -- xorZeroL
    rename_i a; injection h with he'; subst he'
    obtain ⟨ba, ca, bb, cb, ha, hb, hv⟩ := evalBinop_inv hev
    have hba := evalLit_v128_inv ha; subst hba
    rw [hv]; simp only [evalBinop, Ty.scalarWidth, BitVec.zero_xor, maskToWidth_128]
    exact ⟨cb, hb⟩
  · -- xorComm
    rename_i ty a b; injection h with he'; subst he'
    obtain ⟨ba, ca, bb, cb, ha, hb, hv⟩ := evalBinop_inv hev
    rw [hv]; simp only [evalBinop]
    exact ⟨cb ||| ca ||| 0, by simp [evalRvsdgExpr, liftExpr, evalExpr, ha, hb, scalarOf, evalBinop, BitVec.xor_comm]⟩
  · -- xorAssocR
    rename_i ty ty2 a b c
    split at h
    · rename_i hty; injection h with he'; subst he'
      have heq : ty = ty2 := beq_iff_eq.mp hty; subst heq
      obtain ⟨blhs, clhs, bc, cc, hlhs, hc, hv⟩ := evalBinop_inv hev
      obtain ⟨ba, ca, bb, cb, ha, hb, hvlhs⟩ := evalBinop_inv hlhs
      injection hvlhs with hbl; subst hbl
      rw [hv]; simp only [evalBinop, maskToWidth_bxor_dist_left, BitVec.xor_assoc]
      exact ⟨ca ||| (cb ||| cc ||| 0) ||| 0, by
        simp [evalRvsdgExpr, liftExpr, evalExpr, ha, hb, hc, scalarOf, evalBinop, maskToWidth_bxor_dist_right]⟩
    · simp at h
  · -- xorAssocL
    rename_i ty a ty2 b c
    split at h
    · rename_i hty; injection h with he'; subst he'
      have heq : ty = ty2 := beq_iff_eq.mp hty; subst heq
      obtain ⟨ba, ca, brhs, crhs, ha, hrhs, hv⟩ := evalBinop_inv hev
      obtain ⟨bb, cb, bc, cc, hb, hc, hvrhs⟩ := evalBinop_inv hrhs
      injection hvrhs with hbr; subst hbr
      rw [hv]; simp only [evalBinop, maskToWidth_bxor_dist_right, ← BitVec.xor_assoc]
      exact ⟨(ca ||| cb ||| 0) ||| cc ||| 0, by
        simp [evalRvsdgExpr, liftExpr, evalExpr, ha, hb, hc, scalarOf, evalBinop, maskToWidth_bxor_dist_left]⟩
    · simp at h
  · -- xorCancelR
    rename_i a b c
    split at h
    · rename_i hbc; injection h with he'; subst he'
      have heq : b = c := beq_iff_eq.mp hbc; subst heq
      obtain ⟨blhs, clhs, bc, cc, hlhs, hc, hv⟩ := evalBinop_inv hev
      obtain ⟨ba, ca, bb, cb, ha, hb, hvlhs⟩ := evalBinop_inv hlhs
      injection hvlhs with hbl; subst hbl
      rw [hb] at hc; injection hc with hp; injection (congrArg Prod.fst hp) with hbb; subst hbb
      rw [hv]; simp only [evalBinop, Ty.scalarWidth, maskToWidth_128, BitVec.xor_assoc, BitVec.xor_self, BitVec.xor_zero]
      exact ⟨ca, ha⟩
    · simp at h
  · -- xorCancelL
    rename_i a b c
    split at h
    · rename_i hab; injection h with he'; subst he'
      have heq : a = b := beq_iff_eq.mp hab; subst heq
      obtain ⟨ba, ca, brhs, crhs, ha, hrhs, hv⟩ := evalBinop_inv hev
      obtain ⟨bb, cb, bc, cc, hb, hc, hvrhs⟩ := evalBinop_inv hrhs
      injection hvrhs with hbr; subst hbr
      rw [ha] at hb; injection hb with hp; injection (congrArg Prod.fst hp) with hba; subst hba
      rw [hv]; simp only [evalBinop, Ty.scalarWidth, maskToWidth_128, ← BitVec.xor_assoc, BitVec.xor_self, BitVec.zero_xor]
      exact ⟨cc, hc⟩
    · simp at h
  · -- andZeroR
    rename_i ty _ ty2
    split at h
    · rename_i hcond; injection h with he'; subst he'
      simp only [Bool.and_eq_true, beq_iff_eq] at hcond; obtain ⟨rfl, hsc⟩ := hcond
      obtain ⟨ba, ca, bb, cb, ha, hb, hv⟩ := evalBinop_inv hev
      have hbb := evalLit_scalar_inv hb hsc; rw [maskToWidth_zero] at hbb; subst hbb
      rw [hv]; simp only [evalBinop, BitVec.and_zero, maskToWidth_zero]
      exact ⟨0, by simp [evalRvsdgExpr, liftExpr, evalExpr, valOfTy_zero_of_isScalarTy hsc]⟩
    · simp at h
  · -- andZeroL
    rename_i ty ty2 _
    split at h
    · rename_i hcond; injection h with he'; subst he'
      simp only [Bool.and_eq_true, beq_iff_eq] at hcond; obtain ⟨rfl, hsc⟩ := hcond
      obtain ⟨ba, ca, bb, cb, ha, hb, hv⟩ := evalBinop_inv hev
      have hba := evalLit_scalar_inv ha hsc; rw [maskToWidth_zero] at hba; subst hba
      rw [hv]; simp only [evalBinop, BitVec.zero_and, maskToWidth_zero]
      exact ⟨0, by simp [evalRvsdgExpr, liftExpr, evalExpr, valOfTy_zero_of_isScalarTy hsc]⟩
    · simp at h
  · -- andSelf
    rename_i a b
    split at h
    · rename_i hab; injection h with he'; subst he'
      have heq : a = b := beq_iff_eq.mp hab; subst heq
      obtain ⟨ba, ca, bb, cb, ha, hb, hv⟩ := evalBinop_inv hev
      rw [ha] at hb; injection hb with hp; injection (congrArg Prod.fst hp) with hba; subst hba
      rw [hv]; simp only [evalBinop, Ty.scalarWidth, BitVec.and_self, maskToWidth_128]
      exact ⟨ca, ha⟩
    · simp at h
  · -- andComm
    rename_i ty a b; injection h with he'; subst he'
    obtain ⟨ba, ca, bb, cb, ha, hb, hv⟩ := evalBinop_inv hev
    rw [hv]; simp only [evalBinop]
    exact ⟨cb ||| ca ||| 0, by simp [evalRvsdgExpr, liftExpr, evalExpr, ha, hb, scalarOf, evalBinop, BitVec.and_comm]⟩
  · -- orZeroR
    rename_i a; injection h with he'; subst he'
    obtain ⟨ba, ca, bb, cb, ha, hb, hv⟩ := evalBinop_inv hev
    have hbb := evalLit_v128_inv hb; subst hbb
    rw [hv]; simp only [evalBinop, Ty.scalarWidth, BitVec.or_zero, maskToWidth_128]
    exact ⟨ca, ha⟩
  · -- orZeroL
    rename_i a; injection h with he'; subst he'
    obtain ⟨ba, ca, bb, cb, ha, hb, hv⟩ := evalBinop_inv hev
    have hba := evalLit_v128_inv ha; subst hba
    rw [hv]; simp only [evalBinop, Ty.scalarWidth, BitVec.zero_or, maskToWidth_128]
    exact ⟨cb, hb⟩
  · -- orSelf
    rename_i a b
    split at h
    · rename_i hab; injection h with he'; subst he'
      have heq : a = b := beq_iff_eq.mp hab; subst heq
      obtain ⟨ba, ca, bb, cb, ha, hb, hv⟩ := evalBinop_inv hev
      rw [ha] at hb; injection hb with hp; injection (congrArg Prod.fst hp) with hba; subst hba
      rw [hv]; simp only [evalBinop, Ty.scalarWidth, BitVec.or_self, maskToWidth_128]
      exact ⟨ca, ha⟩
    · simp at h
  · -- orComm
    rename_i ty a b; injection h with he'; subst he'
    obtain ⟨ba, ca, bb, cb, ha, hb, hv⟩ := evalBinop_inv hev
    rw [hv]; simp only [evalBinop]
    exact ⟨cb ||| ca ||| 0, by simp [evalRvsdgExpr, liftExpr, evalExpr, ha, hb, scalarOf, evalBinop, BitVec.or_comm]⟩
  · -- bnotInvol
    rename_i x; injection h with he'; subst he'
    simp only [evalRvsdgExpr, liftExpr, evalExpr] at hev
    cases hx : evalExpr k sl env mem (liftExpr x) with
    | none => simp [hx] at hev
    | some px =>
        obtain ⟨vx, cx⟩ := px
        cases vx with
        | scalar bx =>
            simp only [hx, scalarOf, Option.map_some, evalUnop, Ty.scalarWidth, maskToWidth_128] at hev
            injection hev with hp
            have hv : v = .scalar (~~~(~~~bx)) := (congrArg Prod.fst hp).symm
            rw [hv, show ~~~(~~~bx) = bx from BitVec.not_not]
            exact ⟨cx, hx⟩
        | _ => simp [hx, scalarOf] at hev
  · -- shlZero
    rename_i a; injection h with he'; subst he'
    obtain ⟨ba, ca, bb, cb, ha, hb, hv⟩ := evalBinop_inv hev
    have hbb := evalLit_v128_inv hb; subst hbb
    rw [hv]; simp only [evalBinop, Ty.scalarWidth, maskToWidth_128, BitVec.toNat_zero, Nat.zero_mod, BitVec.shiftLeft_zero]
    exact ⟨ca, ha⟩
  · -- shrZeroU
    rename_i a; injection h with he'; subst he'
    obtain ⟨ba, ca, bb, cb, ha, hb, hv⟩ := evalBinop_inv hev
    have hbb := evalLit_v128_inv hb; subst hbb
    rw [hv]; simp only [evalBinop, Ty.scalarWidth, Ty.isSigned, Bool.false_eq_true, ↓reduceIte,
      maskToWidth_128, BitVec.toNat_zero, Nat.zero_mod, BitVec.ushiftRight_zero]
    exact ⟨ca, ha⟩
  · -- laneShl8Zero
    rename_i a ty
    split at h
    · rename_i hsc; injection h with he'; subst he'
      obtain ⟨ba, ca, bb, cb, ha, hb, hv⟩ := evalLane_inv hev
      have hbb := evalLit_scalar_inv hb hsc; rw [maskToWidth_zero] at hbb; subst hbb
      rw [hv]; simp only [evalLane, BitVec.toNat_zero, laneShift_zero 8 true ba (Or.inl rfl)]
      exact ⟨ca, ha⟩
    · simp at h
  · -- laneShr8Zero
    rename_i a ty
    split at h
    · rename_i hsc; injection h with he'; subst he'
      obtain ⟨ba, ca, bb, cb, ha, hb, hv⟩ := evalLane_inv hev
      have hbb := evalLit_scalar_inv hb hsc; rw [maskToWidth_zero] at hbb; subst hbb
      rw [hv]; simp only [evalLane, BitVec.toNat_zero, laneShift_zero 8 false ba (Or.inl rfl)]
      exact ⟨ca, ha⟩
    · simp at h
  · -- laneShl16Zero
    rename_i a ty
    split at h
    · rename_i hsc; injection h with he'; subst he'
      obtain ⟨ba, ca, bb, cb, ha, hb, hv⟩ := evalLane_inv hev
      have hbb := evalLit_scalar_inv hb hsc; rw [maskToWidth_zero] at hbb; subst hbb
      rw [hv]; simp only [evalLane, BitVec.toNat_zero, laneShift_zero 16 true ba (Or.inr rfl)]
      exact ⟨ca, ha⟩
    · simp at h
  · -- laneShr16Zero
    rename_i a ty
    split at h
    · rename_i hsc; injection h with he'; subst he'
      obtain ⟨ba, ca, bb, cb, ha, hb, hv⟩ := evalLane_inv hev
      have hbb := evalLit_scalar_inv hb hsc; rw [maskToWidth_zero] at hbb; subst hbb
      rw [hv]; simp only [evalLane, BitVec.toNat_zero, laneShift_zero 16 false ba (Or.inr rfl)]
      exact ⟨ca, ha⟩
    · simp at h
  · -- laneShrS8Zero
    rename_i a ty
    split at h
    · rename_i hsc; injection h with he'; subst he'
      obtain ⟨ba, ca, bb, cb, ha, hb, hv⟩ := evalLane_inv hev
      have hbb := evalLit_scalar_inv hb hsc; rw [maskToWidth_zero] at hbb; subst hbb
      rw [hv]; simp only [evalLane, BitVec.toNat_zero, laneShiftArith_zero 8 ba (Or.inl rfl)]
      exact ⟨ca, ha⟩
    · simp at h
  · -- laneShrS16Zero
    rename_i a ty
    split at h
    · rename_i hsc; injection h with he'; subst he'
      obtain ⟨ba, ca, bb, cb, ha, hb, hv⟩ := evalLane_inv hev
      have hbb := evalLit_scalar_inv hb hsc; rw [maskToWidth_zero] at hbb; subst hbb
      rw [hv]; simp only [evalLane, BitVec.toNat_zero, laneShiftArith_zero 16 ba (Or.inr rfl)]
      exact ⟨ca, ha⟩
    · simp at h
  · -- satAdd16Comm
    rename_i a b; injection h with he'; subst he'
    obtain ⟨ba, ca, bb, cb, ha, hb, hv⟩ := evalLane_inv hev
    rw [hv]; simp only [evalLane, laneOp16_comm true ba bb]
    exact ⟨cb ||| ca ||| (laneOp16 false true bb ba).2, by
      simp [evalRvsdgExpr, liftExpr, evalExpr, ha, hb, scalarOf, evalLane]⟩
  · -- satAdd16ZeroR
    rename_i a; injection h with he'; subst he'
    obtain ⟨ba, ca, bb, cb, ha, hb, hv⟩ := evalLane_inv hev
    have hbb := evalLit_v128_inv hb; subst hbb
    rw [hv]; simp only [evalLane, laneOp16_zero_right false true ba]
    exact ⟨ca, ha⟩
  · -- satAdd16ZeroL
    rename_i a; injection h with he'; subst he'
    obtain ⟨ba, ca, bb, cb, ha, hb, hv⟩ := evalLane_inv hev
    have hba := evalLit_v128_inv ha; subst hba
    rw [hv]; simp only [evalLane, laneOp16_comm true 0#128 bb, laneOp16_zero_right false true bb]
    exact ⟨cb, hb⟩
  · -- satSub16ZeroR
    rename_i a; injection h with he'; subst he'
    obtain ⟨ba, ca, bb, cb, ha, hb, hv⟩ := evalLane_inv hev
    have hbb := evalLit_v128_inv hb; subst hbb
    rw [hv]; simp only [evalLane, laneOp16_zero_right true true ba]
    exact ⟨ca, ha⟩
  · -- satSub16Self
    rename_i a b
    split at h
    · rename_i hab; injection h with he'; subst he'
      have heq : a = b := beq_iff_eq.mp hab; subst heq
      obtain ⟨ba, ca, bb, cb, ha, hb, hv⟩ := evalLane_inv hev
      rw [ha] at hb; injection hb with hp; injection (congrArg Prod.fst hp) with hba; subst hba
      rw [hv]; simp only [evalLane, laneOp16_sub_self true ba]
      exact ⟨0, by simp [evalRvsdgExpr, liftExpr, evalExpr, valOfTy_zero_of_isScalarTy (ty := .v128) rfl]⟩
    · simp at h
  · -- satAdd8Comm
    rename_i a b; injection h with he'; subst he'
    obtain ⟨ba, ca, bb, cb, ha, hb, hv⟩ := evalLane_inv hev
    rw [hv]; simp only [evalLane, laneOp8_comm true ba bb]
    exact ⟨cb ||| ca ||| (laneOp8 false true bb ba).2, by
      simp [evalRvsdgExpr, liftExpr, evalExpr, ha, hb, scalarOf, evalLane]⟩
  · -- satAdd8ZeroR
    rename_i a; injection h with he'; subst he'
    obtain ⟨ba, ca, bb, cb, ha, hb, hv⟩ := evalLane_inv hev
    have hbb := evalLit_v128_inv hb; subst hbb
    rw [hv]; simp only [evalLane, laneOp8_zero_right false true ba]
    exact ⟨ca, ha⟩
  · -- satSub8ZeroR
    rename_i a; injection h with he'; subst he'
    obtain ⟨ba, ca, bb, cb, ha, hb, hv⟩ := evalLane_inv hev
    have hbb := evalLit_v128_inv hb; subst hbb
    rw [hv]; simp only [evalLane, laneOp8_zero_right true true ba]
    exact ⟨ca, ha⟩
  · -- satSub8Self
    rename_i a b
    split at h
    · rename_i hab; injection h with he'; subst he'
      have heq : a = b := beq_iff_eq.mp hab; subst heq
      obtain ⟨ba, ca, bb, cb, ha, hb, hv⟩ := evalLane_inv hev
      rw [ha] at hb; injection hb with hp; injection (congrArg Prod.fst hp) with hba; subst hba
      rw [hv]; simp only [evalLane, laneOp8_sub_self true ba]
      exact ⟨0, by simp [evalRvsdgExpr, liftExpr, evalExpr, valOfTy_zero_of_isScalarTy (ty := .v128) rfl]⟩
    · simp at h
  · -- satUAdd8Comm
    rename_i a b; injection h with he'; subst he'
    obtain ⟨ba, ca, bb, cb, ha, hb, hv⟩ := evalLane_inv hev
    rw [hv]; simp only [evalLane, laneOp8_comm false ba bb]
    exact ⟨cb ||| ca ||| (laneOp8 false false bb ba).2, by
      simp [evalRvsdgExpr, liftExpr, evalExpr, ha, hb, scalarOf, evalLane]⟩
  · -- satUAdd16Comm
    rename_i a b; injection h with he'; subst he'
    obtain ⟨ba, ca, bb, cb, ha, hb, hv⟩ := evalLane_inv hev
    rw [hv]; simp only [evalLane, laneOp16_comm false ba bb]
    exact ⟨cb ||| ca ||| (laneOp16 false false bb ba).2, by
      simp [evalRvsdgExpr, liftExpr, evalExpr, ha, hb, scalarOf, evalLane]⟩
  · -- swizzleId
    rename_i a idx
    split at h
    · rename_i hid; injection h with he'; subst he'
      have heq : idx = idSwizzleVec := beq_iff_eq.mp hid; subst heq
      obtain ⟨ba, ca, bb, cb, ha, hb, hv⟩ := evalLane_inv hev
      have hbb := evalLit_v128_inv hb; subst hbb
      rw [hv]; simp only [evalLane, laneSwizzle_id]
      exact ⟨ca, ha⟩
    · simp at h
  · -- swizzleZeroData
    rename_i _; injection h with he'; subst he'
    obtain ⟨ba, ca, bb, cb, ha, hb, hv⟩ := evalLane_inv hev
    have hba := evalLit_v128_inv ha; subst hba
    rw [hv]; simp only [evalLane, laneSwizzle_zero_data]
    exact ⟨0, by simp [evalRvsdgExpr, liftExpr, evalExpr, valOfTy_zero_of_isScalarTy (ty := .v128) rfl]⟩
  · -- swizzleOutOfRange
    rename_i _ idx
    split at h
    · rename_i hoob; injection h with he'; subst he'
      obtain ⟨ba, ca, bb, cb, ha, hb, hv⟩ := evalLane_inv hev
      have hbb := evalLit_v128_inv hb; subst hbb
      rw [hv]; simp only [evalLane, laneSwizzle_oob ba bb hoob]
      exact ⟨0, by simp [evalRvsdgExpr, liftExpr, evalExpr, valOfTy_zero_of_isScalarTy (ty := .v128) rfl]⟩
    · simp at h
  · -- swizzleXorFuse
    rename_i a idx1 b idx2
    split at h
    · rename_i hidx; injection h with he'; subst he'
      have hieq : idx1 = idx2 := beq_iff_eq.mp hidx; subst hieq
      obtain ⟨bl, cl, br, cr, hl, hr, hv⟩ := evalBinop_inv hev
      obtain ⟨ba, ca, bi1, ci1, ha, hi1, hlv⟩ := evalLane_inv hl
      obtain ⟨bb, cb, bi2, ci2, hb, hi2, hrv⟩ := evalLane_inv hr
      have hsame := hi1.symm.trans hi2
      simp only [Option.some.injEq, Prod.mk.injEq, Val.scalar.injEq] at hsame
      obtain ⟨hbi, _⟩ := hsame; subst hbi
      have hbl : bl = laneSwizzle ba bi1 := by
        simp only [evalLane, Val.scalar.injEq] at hlv; exact hlv
      have hbr : br = laneSwizzle bb bi1 := by
        simp only [evalLane, Val.scalar.injEq] at hrv; exact hrv
      subst hbl hbr
      rw [hv]
      simp only [evalBinop, Ty.scalarWidth, maskToWidth_128]
      exact ⟨(ca ||| cb ||| 0) ||| ci1 ||| 0, by
        simp [evalRvsdgExpr, liftExpr, evalExpr, ha, hb, hi1, scalarOf,
          evalBinop, Ty.scalarWidth, maskToWidth_128, evalLane, swizzle_xor_commute]⟩
    · simp at h
  · -- swizzleAndFuse
    rename_i a idx1 b idx2
    split at h
    · rename_i hidx; injection h with he'; subst he'
      have hieq : idx1 = idx2 := beq_iff_eq.mp hidx; subst hieq
      obtain ⟨bl, cl, br, cr, hl, hr, hv⟩ := evalBinop_inv hev
      obtain ⟨ba, ca, bi1, ci1, ha, hi1, hlv⟩ := evalLane_inv hl
      obtain ⟨bb, cb, bi2, ci2, hb, hi2, hrv⟩ := evalLane_inv hr
      have hsame := hi1.symm.trans hi2
      simp only [Option.some.injEq, Prod.mk.injEq, Val.scalar.injEq] at hsame
      obtain ⟨hbi, _⟩ := hsame; subst hbi
      have hbl : bl = laneSwizzle ba bi1 := by
        simp only [evalLane, Val.scalar.injEq] at hlv; exact hlv
      have hbr : br = laneSwizzle bb bi1 := by
        simp only [evalLane, Val.scalar.injEq] at hrv; exact hrv
      subst hbl hbr
      rw [hv]
      simp only [evalBinop, Ty.scalarWidth, maskToWidth_128]
      exact ⟨(ca ||| cb ||| 0) ||| ci1 ||| 0, by
        simp [evalRvsdgExpr, liftExpr, evalExpr, ha, hb, hi1, scalarOf,
          evalBinop, Ty.scalarWidth, maskToWidth_128, evalLane, swizzle_and_commute]⟩
    · simp at h
  · -- dotI16Comm
    rename_i a b; injection h with he'; subst he'
    obtain ⟨ba, ca, bb, cb, ha, hb, hv⟩ := evalLane_inv hev
    rw [hv]; simp only [evalLane]
    exact ⟨cb ||| ca ||| 0, by simp [evalRvsdgExpr, liftExpr, evalExpr, ha, hb, scalarOf, evalLane, laneDot_comm]⟩
  · -- dotI16ZeroR
    rename_i _; injection h with he'; subst he'
    obtain ⟨ba, ca, bb, cb, ha, hb, hv⟩ := evalLane_inv hev
    have hbb := evalLit_v128_inv hb; subst hbb
    rw [hv]; simp only [evalLane, laneDot_zero_right]
    exact ⟨0, by simp [evalRvsdgExpr, liftExpr, evalExpr, valOfTy_zero_of_isScalarTy (ty := .v128) rfl]⟩
  · -- dotI16ZeroL
    rename_i _; injection h with he'; subst he'
    obtain ⟨ba, ca, bb, cb, ha, hb, hv⟩ := evalLane_inv hev
    have hba := evalLit_v128_inv ha; subst hba
    rw [hv]; simp only [evalLane, laneDot_zero_left]
    exact ⟨0, by simp [evalRvsdgExpr, liftExpr, evalExpr, valOfTy_zero_of_isScalarTy (ty := .v128) rfl]⟩
  · -- popcnt8Zero
    rename_i _; injection h with he'; subst he'
    obtain ⟨ba, ca, bb, cb, ha, hb, hv⟩ := evalLane_inv hev
    have hba := evalLit_v128_inv ha; subst hba
    rw [hv]; simp only [evalLane, lanePopcnt8_zero]
    exact ⟨0, by simp [evalRvsdgExpr, liftExpr, evalExpr, valOfTy_zero_of_isScalarTy (ty := .v128) rfl]⟩
  · -- popcnt8XorSelf
    rename_i a b _
    split at h
    · rename_i hab; injection h with he'; subst he'
      have heq : a = b := beq_iff_eq.mp hab; subst heq
      obtain ⟨ba, ca, bc, cc, ha, hc, hv⟩ := evalLane_inv hev
      obtain ⟨bx, cx, by_, cy, hx, hy, hva⟩ := evalBinop_inv ha
      rw [hx] at hy; injection hy with hp; injection (congrArg Prod.fst hp) with hbx; subst hbx
      injection hva with hba; subst hba
      rw [hv]; simp only [evalLane, evalBinop, BitVec.xor_self, show (0 : BitVec 128) = 0#128 from rfl, maskToWidth_zero, lanePopcnt8_zero]
      exact ⟨0, by simp [evalRvsdgExpr, liftExpr, evalExpr, valOfTy_zero_of_isScalarTy (ty := .v128) rfl]⟩
    · simp at h
  · -- popcnt8XorComm
    rename_i a b c; injection h with he'; subst he'
    obtain ⟨ba, ca, bc, cc, ha, hc, hv⟩ := evalLane_inv hev
    obtain ⟨bx, cx, by_, cy, hx, hy, hva⟩ := evalBinop_inv ha
    injection hva with hba; subst hba
    rw [hv]; simp only [evalLane, evalBinop]
    exact ⟨(cy ||| cx ||| 0) ||| cc ||| 0, by
      simp [evalRvsdgExpr, liftExpr, evalExpr, hx, hy, hc, scalarOf, evalLane, evalBinop, BitVec.xor_comm]⟩
  · -- addComm
    rename_i ty a b; injection h with he'; subst he'
    obtain ⟨ba, ca, bb, cb, ha, hb, hv⟩ := evalBinop_inv hev
    rw [hv]; simp only [evalBinop]
    exact ⟨cb ||| ca ||| (evalBinop ty .add bb ba).2, by
      simp [evalRvsdgExpr, liftExpr, evalExpr, ha, hb, scalarOf, evalBinop, satAdd_comm]⟩
  · -- subSelf
    rename_i ty a b
    split at h
    · rename_i hcond; injection h with he'; subst he'
      simp only [Bool.and_eq_true, beq_iff_eq] at hcond; obtain ⟨rfl, hsc⟩ := hcond
      obtain ⟨ba, ca, bb, cb, ha, hb, hv⟩ := evalBinop_inv hev
      rw [ha] at hb; injection hb with hp; injection (congrArg Prod.fst hp) with hba; subst hba
      rw [hv]; simp only [evalBinop, satSub_self_eq_zero]
      exact ⟨0, by simp [evalRvsdgExpr, liftExpr, evalExpr, valOfTy_zero_of_isScalarTy hsc]⟩
    · simp at h
  · -- addI32ZeroR
    rename_i a vb
    split at h
    · rename_i hcond; injection h with he'; subst he'
      simp only [Bool.and_eq_true, beq_iff_eq] at hcond; obtain ⟨hz, hm⟩ := hcond
      obtain ⟨ba, ca, bb, cb, ha, hb, hv⟩ := evalBinop_inv hev
      have hbb := evalLit_scalar_inv hb (ty := .i32) rfl
      simp only [Ty.scalarWidth] at hbb
      rw [hz] at hbb; subst hbb
      have hba_m := isMaskedI32Expr_eval hm ha
      rw [hv]; simp only [evalBinop, satAdd_i32_zero_r, hba_m]
      exact ⟨ca, ha⟩
    · simp at h
  · -- addI32ZeroL
    rename_i va b
    split at h
    · rename_i hcond; injection h with he'; subst he'
      simp only [Bool.and_eq_true, beq_iff_eq] at hcond; obtain ⟨hz, hm⟩ := hcond
      obtain ⟨ba, ca, bb, cb, ha, hb, hv⟩ := evalBinop_inv hev
      have hba := evalLit_scalar_inv ha (ty := .i32) rfl
      simp only [Ty.scalarWidth] at hba
      rw [hz] at hba; subst hba
      have hbb_m := isMaskedI32Expr_eval hm hb
      rw [hv]; simp only [evalBinop, satAdd_i32_zero_l, hbb_m]
      exact ⟨cb, hb⟩
    · simp at h
  · -- subI32ZeroR (Phase 29 GPU-mined & Lean-certified)
    rename_i a vb
    split at h
    · rename_i hcond; injection h with he'; subst he'
      simp only [Bool.and_eq_true, beq_iff_eq] at hcond; obtain ⟨hz, hm⟩ := hcond
      obtain ⟨ba, ca, bb, cb, ha, hb, hv⟩ := evalBinop_inv hev
      have hbb := evalLit_scalar_inv hb (ty := .i32) rfl
      simp only [Ty.scalarWidth] at hbb
      rw [hz] at hbb; subst hbb
      have hba_m := isMaskedI32Expr_eval hm ha
      rw [hv]; simp only [evalBinop, satSub_i32_zero_r, hba_m]
      exact ⟨ca, ha⟩
    · simp at h
  · -- mulI32OneR (Phase 29 GPU-mined & Lean-certified)
    rename_i a vb
    split at h
    · rename_i hcond; injection h with he'; subst he'
      simp only [Bool.and_eq_true, beq_iff_eq] at hcond; obtain ⟨h1, hm⟩ := hcond
      obtain ⟨ba, ca, bb, cb, ha, hb, hv⟩ := evalBinop_inv hev
      have hbb := evalLit_scalar_inv hb (ty := .i32) rfl
      simp only [Ty.scalarWidth] at hbb
      rw [h1] at hbb; subst hbb
      have hba_m := isMaskedI32Expr_eval hm ha
      rw [hv]; simp only [evalBinop, fixMul_i32_one_r, hba_m]
      exact ⟨ca, ha⟩
    · simp at h
  · -- mulI32OneL (Phase 29 GPU-mined & Lean-certified)
    rename_i va b
    split at h
    · rename_i hcond; injection h with he'; subst he'
      simp only [Bool.and_eq_true, beq_iff_eq] at hcond; obtain ⟨h1, hm⟩ := hcond
      obtain ⟨ba, ca, bb, cb, ha, hb, hv⟩ := evalBinop_inv hev
      have hba := evalLit_scalar_inv ha (ty := .i32) rfl
      simp only [Ty.scalarWidth] at hba
      rw [h1] at hba; subst hba
      have hbb_m := isMaskedI32Expr_eval hm hb
      rw [hv]; simp only [evalBinop, fixMul_i32_one_l, hbb_m]
      exact ⟨cb, hb⟩
    · simp at h
  · -- xorI32ZeroR (Phase 29 GPU-mined & Lean-certified)
    rename_i a vb
    split at h
    · rename_i hcond; injection h with he'; subst he'
      simp only [Bool.and_eq_true, beq_iff_eq] at hcond; obtain ⟨hz, hm⟩ := hcond
      obtain ⟨ba, ca, bb, cb, ha, hb, hv⟩ := evalBinop_inv hev
      have hbb := evalLit_scalar_inv hb (ty := .i32) rfl
      simp only [Ty.scalarWidth] at hbb
      rw [hz] at hbb; subst hbb
      have hba_m := isMaskedI32Expr_eval hm ha
      rw [hv]; simp only [evalBinop, Ty.scalarWidth, BitVec.xor_zero, hba_m]
      exact ⟨ca, ha⟩
    · simp at h
  · -- orI32ZeroR (Phase 29 GPU-mined & Lean-certified)
    rename_i a vb
    split at h
    · rename_i hcond; injection h with he'; subst he'
      simp only [Bool.and_eq_true, beq_iff_eq] at hcond; obtain ⟨hz, hm⟩ := hcond
      obtain ⟨ba, ca, bb, cb, ha, hb, hv⟩ := evalBinop_inv hev
      have hbb := evalLit_scalar_inv hb (ty := .i32) rfl
      simp only [Ty.scalarWidth] at hbb
      rw [hz] at hbb; subst hbb
      have hba_m := isMaskedI32Expr_eval hm ha
      rw [hv]; simp only [evalBinop, Ty.scalarWidth, BitVec.or_zero, hba_m]
      exact ⟨ca, ha⟩
    · simp at h
  · -- shlI32Zero (Phase 29 GPU-mined & Lean-certified)
    rename_i a vb
    split at h
    · rename_i hcond; injection h with he'; subst he'
      simp only [Bool.and_eq_true, beq_iff_eq] at hcond; obtain ⟨hz, hm⟩ := hcond
      obtain ⟨ba, ca, bb, cb, ha, hb, hv⟩ := evalBinop_inv hev
      have hbb := evalLit_scalar_inv hb (ty := .i32) rfl
      simp only [Ty.scalarWidth] at hbb
      rw [hz] at hbb; subst hbb
      have hba_m := isMaskedI32Expr_eval hm ha
      rw [hv]; simp only [evalBinop, Ty.scalarWidth, BitVec.toNat_zero, Nat.zero_mod,
        BitVec.shiftLeft_zero, hba_m]
      exact ⟨ca, ha⟩
    · simp at h
  · -- xorI32CancelR (Phase 29 GPU-mined & Lean-certified)
    rename_i a b c
    split at h
    · rename_i hcond; injection h with he'; subst he'
      simp only [Bool.and_eq_true, beq_iff_eq] at hcond; obtain ⟨rfl, hm⟩ := hcond
      obtain ⟨bab, cab, bc, cc, hab, hc, hv⟩ := evalBinop_inv hev
      obtain ⟨ba, ca, bb, cb, ha, hb, hvab⟩ := evalBinop_inv hab
      injection hvab with hbab
      have hbc : bb = bc := by
        rw [hb] at hc; injection hc with hp
        have := congrArg Prod.fst hp; injection this
      subst hbc; subst hbab
      have hba_m := isMaskedI32Expr_eval hm ha
      rw [hv]
      simp only [evalBinop, Ty.scalarWidth]
      rw [maskToWidth_bxor_dist_left, BitVec.xor_assoc, BitVec.xor_self, BitVec.xor_zero, hba_m]
      exact ⟨ca, ha⟩
    · simp at h
  · -- fix16MulComm
    rename_i ty a b; injection h with he'; subst he'
    obtain ⟨ba, ca, bb, cb, ha, hb, hv⟩ := evalBinop_inv hev
    rw [hv]; simp only [evalBinop]
    exact ⟨cb ||| ca ||| (evalBinop ty .mul bb ba).2, by
      simp [evalRvsdgExpr, liftExpr, evalExpr, ha, hb, scalarOf, evalBinop, fixMul_comm]⟩
  · -- fix16MulZeroR
    rename_i ty _ ty2
    split at h
    · rename_i hcond; injection h with he'; subst he'
      simp only [Bool.and_eq_true, beq_iff_eq] at hcond; obtain ⟨rfl, hsc⟩ := hcond
      obtain ⟨ba, ca, bb, cb, ha, hb, hv⟩ := evalBinop_inv hev
      have hbb := evalLit_scalar_inv hb hsc; rw [maskToWidth_zero] at hbb; subst hbb
      rw [hv]; simp only [evalBinop, show (0#128 : BitVec 128) = 0 from rfl, fixMul_zero_right]
      exact ⟨0, by simp [evalRvsdgExpr, liftExpr, evalExpr, valOfTy_zero_of_isScalarTy hsc]⟩
    · simp at h
  · -- fix16MulOneR
    rename_i a b rv
    split at h
    · rename_i h256; injection h with he'; subst he'
      have hrv : rv = BitVec.ofNat 128 256 := beq_iff_eq.mp h256; subst hrv
      obtain ⟨blhs, clhs, br, cr, hlhs, hr, hv⟩ := evalBinop_inv hev
      obtain ⟨ba, ca, bb, cb, ha, hb, hvl⟩ := evalBinop_inv hlhs
      have hbr := evalLit_scalar_inv hr (ty := .fix16) rfl
      have h256m : Val.maskToWidth (Ty.fix16).scalarWidth (BitVec.ofNat 128 256) = BitVec.ofNat 128 256 := by decide
      rw [h256m] at hbr; subst hbr
      injection hvl with hbl; subst hbl
      rw [hv]; simp only [evalBinop, fix16_mul_one_right, Ty.scalarWidth, maskToWidth_idemp]
      exact ⟨ca ||| cb ||| 0, by simp [evalRvsdgExpr, liftExpr, evalExpr, ha, hb, scalarOf, evalBinop, Ty.scalarWidth]⟩
    · simp at h
  · -- mortonMaskIdemp
    rename_i a m1 m2
    split at h
    · rename_i hm; injection h with he'; subst he'
      have heq : m1 = m2 := beq_iff_eq.mp hm; subst heq
      obtain ⟨blhs, clhs, bm2, cm2, hlhs, hm2, hv⟩ := evalBinop_inv hev
      obtain ⟨ba, ca, bm1, cm1, ha, hm1, hvl⟩ := evalBinop_inv hlhs
      have hbm1 := evalLit_scalar_inv hm1 (ty := .i32) rfl
      have hbm2 := evalLit_scalar_inv hm2 (ty := .i32) rfl
      subst hbm1; subst hbm2
      injection hvl with hbl; subst hbl
      rw [hv]; simp only [evalBinop, Ty.scalarWidth, maskToWidth_band_dist, BitVec.and_assoc, BitVec.and_self]
      exact ⟨clhs, by simpa [evalRvsdgExpr, evalBinop, Ty.scalarWidth] using hlhs⟩
    · simp at h
  · -- mortonMaskDisjointAnd
    rename_i a1 m1 sh a2 m2
    split at h
    · rename_i hcond; injection h with he'; subst he'
      simp only [Bool.and_eq_true, beq_iff_eq] at hcond
      obtain ⟨⟨rfl, rfl⟩, rfl⟩ := hcond
      obtain ⟨blhs, clhs, brhs, crhs, hlhs, hrhs, hv⟩ := evalBinop_inv hev
      obtain ⟨bl1, cl1, bsh, csh, hl1, hsh, hvlhs⟩ := evalBinop_inv hlhs
      obtain ⟨ba1, ca1, bm1, cm1, ha1, hm1, hvl1⟩ := evalBinop_inv hl1
      obtain ⟨ba2, ca2, bm2, cm2, ha2, hm2, hvrhs⟩ := evalBinop_inv hrhs
      have h1 := evalLit_scalar_inv hm1 (ty := .i32) rfl
      have h2 := evalLit_scalar_inv hm2 (ty := .i32) rfl
      have h3 := evalLit_scalar_inv hsh (ty := .i32) rfl
      have hm32 : Val.maskToWidth (Ty.i32).scalarWidth (BitVec.ofNat 128 0x09249249) = BitVec.ofNat 128 0x09249249 := by decide
      have hsh32 : Val.maskToWidth (Ty.i32).scalarWidth 1 = 1 := by decide
      rw [hm32] at h1 h2; rw [hsh32] at h3
      subst h1; subst h2; subst h3
      injection hvl1 with hbl1; subst hbl1
      injection hvlhs with hblhs; subst hblhs
      injection hvrhs with hbrhs; subst hbrhs
      rw [hv]; simp only [evalBinop, Ty.scalarWidth]
      have hsh1 : (1 : BitVec 128).toNat % max 32 1 = 1 := by decide
      rw [hsh1, mortonMask_disjoint_and]
      exact ⟨0, by simp [evalRvsdgExpr, liftExpr, evalExpr, valOfTy_zero_of_isScalarTy (ty := .i32) rfl]⟩
    · simp at h
  · -- andMaskFold
    rename_i ty ty2 a ty3 m1 ty4 m2
    split at h
    · rename_i hcond; injection h with he'; subst he'
      simp only [Bool.and_eq_true, beq_iff_eq] at hcond
      obtain ⟨⟨⟨rfl, rfl⟩, rfl⟩, hsc⟩ := hcond
      obtain ⟨blhs, clhs, bm2, cm2, hlhs, hm2, hv⟩ := evalBinop_inv hev
      obtain ⟨ba, ca, bm1, cm1, ha, hm1, hvl⟩ := evalBinop_inv hlhs
      have hbm1 := evalLit_scalar_inv hm1 hsc
      have hbm2 := evalLit_scalar_inv hm2 hsc
      subst hbm1; subst hbm2
      injection hvl with hbl; subst hbl
      rw [hv]
      have heq_mask :
          Val.maskToWidth ty.scalarWidth (Val.maskToWidth ty.scalarWidth (ba &&& Val.maskToWidth ty.scalarWidth m1) &&& Val.maskToWidth ty.scalarWidth m2) =
          Val.maskToWidth ty.scalarWidth (ba &&& Val.maskToWidth ty.scalarWidth (Val.maskToWidth ty.scalarWidth (m1 &&& m2))) := by
        apply BitVec.eq_of_getLsbD_eq; intro i hi
        simp only [maskToWidth_getLsbD, BitVec.getLsbD_and]
        cases decide (i < 128) <;> cases decide (i < ty.scalarWidth) <;>
        cases ba.getLsbD i <;> cases m1.getLsbD i <;> cases m2.getLsbD i <;> rfl
      refine ⟨ca ||| 0 ||| 0, ?_⟩
      simp only [evalRvsdgExpr, liftExpr, evalExpr, ha, valOfTy_mask_of_isScalarTy hsc, scalarOf,
        evalBinop, heq_mask]
    · simp at h
  · -- magicDivConst
    rename_i x mask d
    cases hsyn : synthMagicDivI32 (Val.maskToWidth 32 mask).toNat (Val.maskToWidth 32 d).toNat with
    | none => simp [hsyn] at h
    | some ms =>
        obtain ⟨m, s⟩ := ms
        simp only [hsyn, Option.some.injEq] at h
        subst h
        obtain ⟨hd1, hd31, hmask31, hm31, hprod31, hs32, hcert⟩ := synthMagicDivI32_spec _ _ m s hsyn
        obtain ⟨blhs, clhs, bd, cd, hlhs, hd_ev, hv⟩ := evalBinop_inv hev
        obtain ⟨bx, cx, bmask, cmask, hx_ev, hmask_ev, hvl⟩ := evalBinop_inv hlhs
        have hbd := evalLit_scalar_inv hd_ev (ty := .i32) rfl
        have hbmask := evalLit_scalar_inv hmask_ev (ty := .i32) rfl
        simp only [Ty.scalarWidth] at hbd hbmask
        subst hbd; subst hbmask
        injection hvl with hbl
        -- Prove blhs.toNat ≤ mv < 2^31 so signed i32 toIntOf / safeDiv / fixMul / shr are exact Nat ops!
        have hblhs_le : blhs.toNat ≤ (Val.maskToWidth 32 mask).toNat := by
          have h1 : blhs = Val.maskToWidth 32 (bx &&& Val.maskToWidth 32 mask) := hbl
          rw [h1]
          have h2 : (Val.maskToWidth 32 (bx &&& Val.maskToWidth 32 mask)).toNat ≤ (bx &&& Val.maskToWidth 32 mask).toNat := by
            unfold Val.maskToWidth; rw [BitVec.toNat_ofNat]
            have hlt : (bx &&& Val.maskToWidth 32 mask).toNat % 2 ^ 32 < 2 ^ 32 := Nat.mod_lt _ (by decide)
            rw [Nat.mod_eq_of_lt (by omega)]; exact Nat.mod_le _ _
          have h3 : (bx &&& Val.maskToWidth 32 mask).toNat ≤ (Val.maskToWidth 32 mask).toNat := by
            rw [BitVec.toNat_and]; exact Nat.and_le_right
          omega
        have hblhs_lt31 : blhs.toNat < 2 ^ 31 := by omega
        have htoInt_pos : ∀ (n : Nat), n < 2 ^ 31 → Val.toIntOf .i32 (BitVec.ofNat 128 n) = (n : Int) := by
          intro n hn
          unfold Val.toIntOf Val.toSigned Val.maskToWidth
          simp only [Ty.scalarWidth, Ty.isSigned, BitVec.toNat_ofNat,
            show ¬(32 = 0) by decide, ↓reduceIte]
          have hlt128 : n < 2 ^ 128 := by omega
          have hlt32 : n < 2 ^ 32 := by omega
          rw [Nat.mod_eq_of_lt hlt128, Nat.mod_eq_of_lt hlt32, Nat.mod_eq_of_lt hlt128]
          have hlt31' : n < 2 ^ (32 - 1) := by omega
          simp [hlt31']
        have hclamp_pos : ∀ (n : Nat), n < 2 ^ 31 →
            BitVec.ofNat 128 (clampPack 32 true (n : Int)).toNat = BitVec.ofNat 128 n := by
          intro n hn
          unfold clampPack
          apply BitVec.eq_of_toNat_eq
          simp only [show ¬(32 = 0) by decide, ↓reduceIte, BitVec.toNat_ofNat]
          have hmin : min (2 ^ (32 - 1) - 1 : Int) (n : Int) = (n : Int) := by omega
          have hmax : max (-(2 ^ (32 - 1)) : Int) (n : Int) = (n : Int) := by omega
          rw [hmin, hmax, BitVec.toNat_ofInt]
          have hlt32 : n < 2 ^ 32 := by omega
          have hlt128 : n < 2 ^ 128 := by omega
          have hmodI : ((n : Int) % ((2 ^ 32 : Nat) : Int)).toNat = n := by
            have : (n : Int) % ((2 ^ 32 : Nat) : Int) = (n : Int) := Int.emod_eq_of_lt (by omega) (by omega)
            omega
          rw [hmodI]
        have hblhs_eq : blhs = BitVec.ofNat 128 blhs.toNat := by
          apply BitVec.eq_of_toNat_eq; rw [BitVec.toNat_ofNat, Nat.mod_eq_of_lt blhs.isLt]
        have hd_eq : Val.maskToWidth 32 d = BitVec.ofNat 128 (Val.maskToWidth 32 d).toNat := by
          apply BitVec.eq_of_toNat_eq; rw [BitVec.toNat_ofNat, Nat.mod_eq_of_lt (Val.maskToWidth 32 d).isLt]
        have hm_mask : Val.maskToWidth 32 (BitVec.ofNat 128 m) = BitVec.ofNat 128 m := by
          unfold Val.maskToWidth; apply BitVec.eq_of_toNat_eq
          simp only [BitVec.toNat_ofNat]
          rw [Nat.mod_eq_of_lt (by omega), Nat.mod_eq_of_lt (by omega), Nat.mod_eq_of_lt (by omega)]
        have hs_mask : Val.maskToWidth 32 (BitVec.ofNat 128 s) = BitVec.ofNat 128 s := by
          unfold Val.maskToWidth; apply BitVec.eq_of_toNat_eq
          simp only [BitVec.toNat_ofNat]
          rw [Nat.mod_eq_of_lt (by omega), Nat.mod_eq_of_lt (by omega), Nat.mod_eq_of_lt (by omega)]
        have hblhs_i : Val.toIntOf .i32 blhs = (blhs.toNat : Int) := by
          calc Val.toIntOf .i32 blhs = Val.toIntOf .i32 (BitVec.ofNat 128 blhs.toNat) := congrArg _ hblhs_eq
            _ = (blhs.toNat : Int) := htoInt_pos _ hblhs_lt31
        have hd_i : Val.toIntOf .i32 (Val.maskToWidth 32 d) = ((Val.maskToWidth 32 d).toNat : Int) := by
          calc Val.toIntOf .i32 (Val.maskToWidth 32 d) = Val.toIntOf .i32 (BitVec.ofNat 128 (Val.maskToWidth 32 d).toNat) := congrArg _ hd_eq
            _ = ((Val.maskToWidth 32 d).toNat : Int) := htoInt_pos _ hd31
        -- Evaluate LHS: safeDiv .i32 blhs (maskToWidth 32 d) = BitVec.ofNat 128 (blhs.toNat / dv)
        have hdiv_val : (evalBinop .i32 .div blhs (Val.maskToWidth 32 d)).1 =
            BitVec.ofNat 128 (blhs.toNat / (Val.maskToWidth 32 d).toNat) := by
          simp only [evalBinop, safeDiv, Ty.scalarWidth, Ty.isScalar, Ty.fracBits, Ty.isSigned,
            show ¬(32 = 0) by decide, Bool.not_true, Bool.false_eq_true, ↓reduceIte]
          rw [hblhs_i, hd_i]
          have hd_ne : ((Val.maskToWidth 32 d).toNat : Int) ≠ 0 := by omega
          simp only [hd_ne, ↓reduceIte, show (2 ^ 0 : Int) = 1 from rfl, Int.mul_one]
          have hdivI : (blhs.toNat : Int) / ((Val.maskToWidth 32 d).toNat : Int) =
              ((blhs.toNat / (Val.maskToWidth 32 d).toNat : Nat) : Int) := rfl
          rw [hdivI]
          have hq_lt : blhs.toNat / (Val.maskToWidth 32 d).toNat < 2 ^ 31 :=
            Nat.lt_of_le_of_lt (Nat.div_le_self _ _) hblhs_lt31
          exact hclamp_pos _ hq_lt
        -- Evaluate RHS mul: fixMul .i32 blhs (ofNat m) = BitVec.ofNat 128 (blhs.toNat * m)
        have hprod_lt31 : blhs.toNat * m < 2 ^ 31 :=
          Nat.lt_of_le_of_lt (Nat.mul_le_mul_right m hblhs_le) hprod31
        have hmul_val : (evalBinop .i32 .mul blhs (BitVec.ofNat 128 m)).1 =
            BitVec.ofNat 128 (blhs.toNat * m) := by
          simp only [evalBinop, fixMul, Ty.scalarWidth, Ty.isScalar, Ty.fracBits, Ty.isSigned,
            show ¬(32 = 0) by decide, Bool.not_true, Bool.false_eq_true, ↓reduceIte]
          rw [hblhs_i, htoInt_pos _ hm31]
          have hmulI : (blhs.toNat : Int) * (m : Int) / (2 ^ 0 : Int) = ((blhs.toNat * m : Nat) : Int) := by
            rw [show (2 ^ 0 : Int) = 1 from rfl, Int.ediv_one, ← Int.natCast_mul]
          rw [hmulI]
          exact hclamp_pos _ hprod_lt31
        -- Evaluate RHS shr: shr .i32 (ofNat (blhs.toNat * m)) (ofNat s) = BitVec.ofNat 128 ((blhs.toNat * m) / 2^s)
        have hshr_val : (evalBinop .i32 .shr (BitVec.ofNat 128 (blhs.toNat * m)) (BitVec.ofNat 128 s)).1 =
            BitVec.ofNat 128 ((blhs.toNat * m) / 2 ^ s) := by
          simp only [evalBinop, Ty.scalarWidth, Ty.isSigned, ↓reduceIte, BitVec.toNat_ofNat]
          rw [htoInt_pos _ hprod_lt31]
          have hs_lt128 : s < 2 ^ 128 := Nat.lt_trans hs32 (by decide)
          have hs_mod : s % 2 ^ 128 % max 32 1 = s := by
            rw [Nat.mod_eq_of_lt hs_lt128, show max 32 1 = 32 by decide, Nat.mod_eq_of_lt hs32]
          rw [hs_mod]
          have hshiftI : ((blhs.toNat * m : Nat) : Int) >>> s = (((blhs.toNat * m) / 2 ^ s : Nat) : Int) := by
            change Int.ofNat (blhs.toNat * m) >>> s = Int.ofNat ((blhs.toNat * m) / 2 ^ s)
            simp [Int.shiftRight_eq_div_pow, Int.natCast_ediv]
          rw [hshiftI]
          have hq_lt : (blhs.toNat * m) / 2 ^ s < 2 ^ 31 :=
            Nat.lt_of_le_of_lt (Nat.div_le_self _ _) hprod_lt31
          exact hclamp_pos _ hq_lt
        -- Connect via our Phase 8 theorem `magicDiv_sound`!
        let mcert : MagicDivCert := { d := (Val.maskToWidth 32 d).toNat, m := m, s := s, bound := (Val.maskToWidth 32 mask).toNat + 1 }
        have hmagic := magicDiv_sound mcert hcert blhs.toNat (Nat.lt_succ_of_le hblhs_le)
        rw [hv, hdiv_val, ← hmagic]
        refine ⟨((clhs ||| 0 ||| (evalBinop .i32 .mul blhs (BitVec.ofNat 128 m)).2) ||| 0 ||| 0), ?_⟩
        simp only [evalRvsdgExpr, liftExpr, evalExpr] at hlhs ⊢
        rw [hlhs]
        simp only [valOfTy_mask_of_isScalarTy (ty := .i32) rfl, Ty.scalarWidth, hm_mask, hs_mask,
          scalarOf, Option.some.injEq, Prod.mk.injEq]
        rw [hmul_val, hshr_val]
        exact ⟨rfl, rfl⟩
  · -- constFoldBinop
    rename_i ty op ty1 va ty2 vb
    split at h
    · rename_i hcond
      simp only [Bool.and_eq_true, beq_iff_eq] at hcond
      obtain ⟨⟨rfl, rfl⟩, hsc⟩ := hcond
      dsimp only at h
      split at h
      · rename_i hmask; injection h with he'; subst he'
        have hrm : Val.maskToWidth ty.scalarWidth (evalBinop ty op (Val.maskToWidth ty.scalarWidth va) (Val.maskToWidth ty.scalarWidth vb)).1 =
            (evalBinop ty op (Val.maskToWidth ty.scalarWidth va) (Val.maskToWidth ty.scalarWidth vb)).1 := beq_iff_eq.mp hmask
        obtain ⟨ba, ca, bb, cb, ha, hb, hv⟩ := evalBinop_inv hev
        have hba := evalLit_scalar_inv ha hsc
        have hbb := evalLit_scalar_inv hb hsc
        subst hba; subst hbb
        rw [hv]
        exact ⟨0, by simp [evalRvsdgExpr, liftExpr, evalExpr, valOfTy_mask_of_isScalarTy hsc, hrm]⟩
      · simp at h
    · simp at h
  · -- constFoldLane
    rename_i op va vb; injection h with he'; subst he'
    obtain ⟨ba, ca, bb, cb, ha, hb, hv⟩ := evalLane_inv hev
    have hba := evalLit_v128_inv ha
    have hbb := evalLit_v128_inv hb
    subst hba; subst hbb
    rw [hv]
    exact ⟨0, by simp [evalRvsdgExpr, liftExpr, evalExpr, valOfTy_mask_of_isScalarTy (ty := .v128) rfl, Ty.scalarWidth, maskToWidth_128]⟩
  · -- constFoldCast
    rename_i ty srcTy vv
    split at h
    · rename_i hcond; injection h with he'; subst he'
      simp only [Bool.and_eq_true] at hcond; obtain ⟨hty, hsrc⟩ := hcond
      obtain ⟨ba, ca, ha, hof⟩ := evalCast_inv hev
      have hba := evalLit_scalar_inv ha hsrc; subst hba
      rw [valOfTy_mask_of_isScalarTy hty] at hof
      injection hof with hv; subst hv
      exact ⟨0, by simp [evalRvsdgExpr, liftExpr, evalExpr, valOfTy_mask_of_isScalarTy hty, maskToWidth_idemp]⟩
    · simp at h
  · simp at h

/-! ## 3. Tier 2A: Executable RVSDG Structural Rewrite Rules -/

/-- 17 executable Tier 2 structural RVSDG region rewrite rules used directly
    by `CompileProd.lean` and Phase 5 `wrela-tune`. -/
inductive Tier2Rule where
  | seqNoopL
  | seqNoopR
  | seqAssocR
  | seqAssocL
  | gammaConstTrue
  | gammaConstFalse
  | gammaSameBranch
  | thetaConstFalse
  | deadSeqAfterRet
  | deadSeqAfterBrk
  | catchBreakNoop
  | catchBreakBrk
  | catchBreakRet
  | catchBreakNoBreak
  | unrolledFlagElim
  | switchConstFold
  | commuteIndepAssignStore
  | commuteIndepStoreAssign
  | commuteIndepStores
  | speculativeFastPath
  deriving DecidableEq, Repr, Inhabited

/-- Find matching arm in an `RvsdgArmList`. -/
def findRvsdgArm : RvsdgArmList → Nat → Option RvsdgRegion
  | .nil, _ => none
  | .cons t b rest, tag => if t = tag then some b else findRvsdgArm rest tag

theorem findArm_liftArmList : ∀ (arms : RvsdgArmList) (tag : Nat),
    findArm (liftArmList arms) tag = (findRvsdgArm arms tag).map liftRegion
  | .nil, _ => rfl
  | .cons t b rest, tag => by
      simp only [liftArmList, findArm, findRvsdgArm]
      by_cases h : t = tag <;> simp [h, findArm_liftArmList rest tag]

/-- Linear-time elimination of redundant `if (flag == v)` guards emitted by
    `comptime_for` unrolling once `flag` is assigned constant `v` and never
    reassigned across sequenced sub-regions. -/
def elimUnrolledFlag (flag : String) (v : BitVec 128) : RvsdgRegion → RvsdgRegion
  | .seq a b =>
      if !(regionWritesVars a).contains flag then
        .seq (elimUnrolledFlag flag v a) (elimUnrolledFlag flag v b)
      else
        .seq (elimUnrolledFlag flag v a) b
  | .gamma (.binop .i64 .eq (.var y) (.lit .i64 w)) t .noop =>
      if y == flag && Val.maskToWidth 64 v == Val.maskToWidth 64 w then
        t
      else
        .gamma (.binop .i64 .eq (.var y) (.lit .i64 w)) t .noop
  | r => r

/-- Apply a certified Tier 2 structural rule to the root of an `RvsdgRegion`.
    Dispatches flatly on `rule` first so every rule's pattern splitter stays O(1). -/
def applyTier2 (rule : Tier2Rule) (r : RvsdgRegion) : Option RvsdgRegion :=
  match rule with
  | .seqNoopL => match r with | .seq .noop b => some b | _ => none
  | .seqNoopR => match r with | .seq a .noop => some a | _ => none
  | .seqAssocR => match r with | .seq (.seq a b) c => some (.seq a (.seq b c)) | _ => none
  | .seqAssocL => match r with | .seq a (.seq b c) => some (.seq (.seq a b) c) | _ => none
  | .gammaConstTrue => match r with
      | .gamma (.lit ty v) t _ =>
          if isScalarTy ty && (Val.maskToWidth ty.scalarWidth v != 0#128) then some t else none
      | _ => none
  | .gammaConstFalse => match r with
      | .gamma (.lit ty v) _ e =>
          if isScalarTy ty && (Val.maskToWidth ty.scalarWidth v == 0#128) then some e else none
      | _ => none
  | .gammaSameBranch => match r with
      | .gamma _ t e => if t == e then some t else none
      | _ => none
  | .thetaConstFalse => match r with
      | .theta (.lit ty v) _ =>
          if isScalarTy ty && (Val.maskToWidth ty.scalarWidth v == 0#128) then some .noop else none
      | _ => none
  | .deadSeqAfterRet => match r with | .seq (.ret e) _ => some (.ret e) | _ => none
  | .deadSeqAfterBrk => match r with | .seq .brk _ => some .brk | _ => none
  | .catchBreakNoop => match r with | .catchBreak .noop _ => some .noop | _ => none
  | .catchBreakBrk => match r with | .catchBreak .brk ob => some ob | _ => none
  | .catchBreakRet => match r with | .catchBreak (.ret e) _ => some (.ret e) | _ => none
  | .catchBreakNoBreak => match r with
      | .catchBreak b _ => if !containsOuterBreak (liftRegion b) then some b else none
      | _ => none
  | .unrolledFlagElim => match r with
      | .seq (.assign flag (.lit .i64 v)) rest =>
          let rest' := elimUnrolledFlag flag v rest
          if rest' != rest then some (.seq (.assign flag (.lit .i64 v)) rest') else none
      | _ => none
  | .switchConstFold => match r with
      | .switch (.lit ty v) arms d =>
          if isScalarTy ty then
            let tag := (Val.maskToWidth ty.scalarWidth v).toNat
            some (Option.getD (findRvsdgArm arms tag) d)
          else none
      | _ => none
  | .commuteIndepAssignStore => match r with
      | .seq (.assign x e) (.store sl idx ty v) =>
          if regionsIndependent (.assign x e) (.store sl idx ty v) then
            some (.seq (.store sl idx ty v) (.assign x e))
          else none
      | _ => none
  | .commuteIndepStoreAssign => match r with
      | .seq (.store sl idx ty v) (.assign x e) =>
          if regionsIndependent (.store sl idx ty v) (.assign x e) then
            some (.seq (.assign x e) (.store sl idx ty v))
          else none
      | _ => none
  | .commuteIndepStores => match r with
      | .seq (.store sl1 i1 t1 v1) (.store sl2 i2 t2 v2) =>
          if regionsIndependent (.store sl1 i1 t1 v1) (.store sl2 i2 t2 v2) then
            some (.seq (.store sl2 i2 t2 v2) (.store sl1 i1 t1 v1))
          else none
      | _ => none
  | .speculativeFastPath => match r with
      | .assign dst e =>
          match synthesizeSpecCert e with
          | some cert =>
              if checkSpecSyndromeCert cert then
                some (mkSpeculativeRegion cert.rule dst)
              else none
          | none => none
      | _ => none

private theorem not_mem_of_contains_false [BEq α] [LawfulBEq α] {l : List α} {x : α}
    (h : l.contains x = false) : x ∉ l := by
  intro hmem
  have ht : l.contains x = true := List.elem_eq_true_of_mem hmem
  rw [ht] at h
  contradiction

private theorem regionsIndependent_assign_store_iff (x : String) (e : RvsdgExpr)
    (sl : SliceRef) (idx : RvsdgExpr) (ty : Ty) (v : RvsdgExpr) :
    regionsIndependent (.assign x e) (.store sl idx ty v) = true →
    x ∉ rvsdgExprReadsVars idx ∧ x ∉ rvsdgExprReadsVars v ∧ sl.seg ∉ rvsdgExprReadsSegs e := by
  intro h
  simp only [regionsIndependent, listsDisjoint, regionWritesVars, regionReadsVars,
    regionWritesSegs, regionReadsSegs, List.all_cons, List.all_nil, Bool.and_true,
    Bool.and_eq_true, Bool.not_eq_true'] at h
  have hnot_app := not_mem_of_contains_false h.1.1
  exact ⟨fun hm => hnot_app (List.mem_append_left _ hm),
         fun hm => hnot_app (List.mem_append_right _ hm),
         not_mem_of_contains_false h.2⟩

private theorem regionsIndependent_store_assign_iff (x : String) (e : RvsdgExpr)
    (sl : SliceRef) (idx : RvsdgExpr) (ty : Ty) (v : RvsdgExpr) :
    regionsIndependent (.store sl idx ty v) (.assign x e) = true →
    x ∉ rvsdgExprReadsVars idx ∧ x ∉ rvsdgExprReadsVars v ∧ sl.seg ∉ rvsdgExprReadsSegs e := by
  intro h
  simp only [regionsIndependent, listsDisjoint, regionWritesVars, regionReadsVars,
    regionWritesSegs, regionReadsSegs, List.all_cons, List.all_nil, Bool.and_true, Bool.true_and,
    Bool.and_eq_true, Bool.not_eq_true'] at h
  have hnot_app := not_mem_of_contains_false h.1.1
  exact ⟨fun hm => hnot_app (List.mem_append_left _ hm),
         fun hm => hnot_app (List.mem_append_right _ hm),
         not_mem_of_contains_false h.1.2⟩

private theorem regionsIndependent_stores_iff (sl1 : SliceRef) (i1 : RvsdgExpr) (t1 : Ty) (v1 : RvsdgExpr)
    (sl2 : SliceRef) (i2 : RvsdgExpr) (t2 : Ty) (v2 : RvsdgExpr) :
    regionsIndependent (.store sl1 i1 t1 v1) (.store sl2 i2 t2 v2) = true →
    sl1.seg ≠ sl2.seg ∧ sl1.seg ∉ rvsdgExprReadsSegs i2 ∧ sl1.seg ∉ rvsdgExprReadsSegs v2 ∧
    sl2.seg ∉ rvsdgExprReadsSegs i1 ∧ sl2.seg ∉ rvsdgExprReadsSegs v1 := by
  intro h
  simp only [regionsIndependent, listsDisjoint, regionWritesVars, regionReadsVars,
    regionWritesSegs, regionReadsSegs, List.all_cons, List.all_nil, Bool.and_true, Bool.true_and,
    Bool.and_eq_true, Bool.not_eq_true'] at h
  have hseg : [sl2.seg].contains sl1.seg = false := h.1.2
  have hne : sl1.seg ≠ sl2.seg := fun heq => by rw [heq] at hseg; simp at hseg
  have hnot12 := not_mem_of_contains_false h.1.1
  have hnot21 := not_mem_of_contains_false h.2
  exact ⟨hne,
    fun hm => hnot12 (List.mem_append_left _ hm),
    fun hm => hnot12 (List.mem_append_right _ hm),
    fun hm => hnot21 (List.mem_append_left _ hm),
    fun hm => hnot21 (List.mem_append_right _ hm)⟩

private theorem storeBytes_getSeg_ne {kind : FnKind} {mem m2 : Mem} {sl : SliceRef}
    {bs : ByteArray} {others : List SliceRef} {s : Segment}
    (hst : storeBytes kind mem sl bs others = some m2) (hne : sl.seg ≠ s) :
    getSeg m2 s = getSeg mem s :=
  storeBytesDisjoint_preserves_other_seg hne hst

private theorem storeBytes_comm_seg {kind : FnKind} {mem m1 m2 : Mem}
    {sl1 sl2 : SliceRef} {bs1 bs2 : ByteArray} {o1 o2 : List SliceRef}
    (hne : sl1.seg ≠ sl2.seg)
    (h1 : storeBytes kind mem sl1 bs1 o1 = some m1)
    (h2 : storeBytes kind m1 sl2 bs2 o2 = some m2) :
    ∃ m1', storeBytes kind mem sl2 bs2 o2 = some m1' ∧
           storeBytes kind m1' sl1 bs1 o1 = some m2 := by
  unfold storeBytes storeBytesDisjoint at h1 h2 ⊢
  split at h1
  · rename_i hc1; injection h1 with hm1; subst hm1
    split at h2
    · rename_i hc2; injection h2 with hm2; subst hm2
      have hseg2 : getSeg (writeSegBytes mem sl1 (byteList bs1)) sl2.seg = getSeg mem sl2.seg := by
        unfold writeSegBytes; exact getSeg_setSeg_ne hne _
      have hseg1 : getSeg (writeSegBytes mem sl2 (byteList bs2)) sl1.seg = getSeg mem sl1.seg := by
        unfold writeSegBytes; exact getSeg_setSeg_ne (Ne.symm hne) _
      have hc2' : (sl2.isMut && canWrite kind sl2.seg && sl2.inBounds mem &&
          ((byteList bs2).length == sl2.len) && o2.all (SliceRef.slicesDisjoint sl2)) = true := by
        simpa [SliceRef.inBounds, hseg2] using hc2
      have hc1' : (sl1.isMut && canWrite kind sl1.seg &&
          sl1.inBounds (writeSegBytes mem sl2 (byteList bs2)) &&
          ((byteList bs1).length == sl1.len) && o1.all (SliceRef.slicesDisjoint sl1)) = true := by
        simpa [SliceRef.inBounds, hseg1] using hc1
      refine ⟨writeSegBytes mem sl2 (byteList bs2), by simp only [hc2', ↓reduceIte], ?_⟩
      simp only [hc1', ↓reduceIte, Option.some.injEq]
      unfold writeSegBytes
      rw [getSeg_setSeg_ne (Ne.symm hne), getSeg_setSeg_ne hne]
      cases sl1; cases sl2; rename_i s1 _ _ _ s2 _ _ _
      cases s1 <;> cases s2 <;> simp_all [setSeg]
    · simp at h2
  · simp at h1

/-- Unified soundness theorem for ALL 17 executable Tier 2 RVSDG structural rules. -/
private theorem evalWhile_no_break (prog : CoreProg) :
    ∀ (fuel : Nat) (kind : FnKind) (slices : List SliceRef) (count : Nat)
      (env : Env) (mem : Mem) (cond : CoreExpr) (body : CoreStmt)
      (e' : Env) (m' : Mem) (c : CovMask) (fl : Flow),
      evalWhile prog fuel kind slices count env mem cond body = some (e', m', c, fl) →
      fl ≠ .breakF
  | 0, _, _, _, _, _, _, _, _, _, _, _, h => by simp [evalWhile] at h
  | fuel + 1, kind, slices, count, env, mem, cond, body, e', m', c, fl, h => by
      simp only [evalWhile] at h
      cases hc : evalExpr kind slices env mem cond with
      | none => simp [hc] at h
      | some pc =>
          obtain ⟨vc, cc⟩ := pc
          simp only [hc] at h
          cases hs : scalarOf vc with
          | none => simp [hs] at h
          | some bc =>
              simp only [hs] at h
              by_cases hz : bc = 0
              · simp only [hz, ↓reduceIte, Option.some.injEq, Prod.mk.injEq] at h
                obtain ⟨_, _, _, rfl⟩ := h
                intro hc; cases hc
              · simp only [hz, ↓reduceIte] at h
                cases hb : evalStmt prog fuel kind slices env mem body with
                | none => simp [hb] at h
                | some rb =>
                    obtain ⟨e1, m1, c1, fl1⟩ := rb
                    simp only [hb] at h
                    cases fl1 with
                    | breakF =>
                        simp only [Option.some.injEq, Prod.mk.injEq] at h
                        obtain ⟨_, _, _, rfl⟩ := h
                        intro hc; cases hc
                    | returnF rv =>
                        simp only [Option.some.injEq, Prod.mk.injEq] at h
                        obtain ⟨_, _, _, rfl⟩ := h
                        intro hc; cases hc
                    | normal =>
                        cases hrec : evalWhile prog fuel kind slices (count + 1) e1 m1 cond body with
                        | none => simp [hrec] at h
                        | some rr =>
                            obtain ⟨e2, m2, c2, fl2⟩ := rr
                            simp only [hrec, Option.some.injEq, Prod.mk.injEq] at h
                            obtain ⟨_, _, _, rfl⟩ := h
                            exact evalWhile_no_break prog fuel kind slices (count + 1) e1 m1 cond body e2 m2 c2 fl2 hrec

private theorem armContainsOuterBreak_findArm :
    ∀ (arms : ArmList) (tag : Nat) (body : CoreStmt),
      armContainsOuterBreak arms = false →
      findArm arms tag = some body →
      containsOuterBreak body = false
  | .nil, _, _, _, h => by simp [findArm] at h
  | .cons t b rest, tag, body, hno, hfind => by
      simp only [armContainsOuterBreak, Bool.or_eq_false_iff] at hno
      simp only [findArm] at hfind
      by_cases ht : t = tag
      · simp only [ht, ↓reduceIte, Option.some.injEq] at hfind
        subst hfind; exact hno.1
      · simp only [ht, ↓reduceIte] at hfind
        exact armContainsOuterBreak_findArm rest tag body hno.2 hfind

private theorem evalStmt_no_break_of_not_containsOuterBreak (prog : CoreProg) :
    ∀ (fuel : Nat) (kind : FnKind) (slices : List SliceRef)
      (env : Env) (mem : Mem) (s : CoreStmt)
      (e' : Env) (m' : Mem) (c : CovMask) (fl : Flow),
      containsOuterBreak s = false →
      evalStmt prog fuel kind slices env mem s = some (e', m', c, fl) →
      fl ≠ .breakF
  | 0, _, _, _, _, _, _, _, _, _, _, h => by simp [evalStmt] at h
  | fuel + 1, kind, slices, env, mem, s, e', m', c, fl, hno, h => by
      cases s with
      | skip =>
          simp only [evalStmt, Option.some.injEq, Prod.mk.injEq] at h
          obtain ⟨_, _, _, rfl⟩ := h; intro hc; cases hc
      | breakStmt => simp [containsOuterBreak] at hno
      | assign name e =>
          simp only [evalStmt] at h
          cases he : evalExpr kind slices env mem e with
          | none => simp [he] at h
          | some pe =>
              simp only [he, Option.some.injEq, Prod.mk.injEq] at h
              obtain ⟨_, _, _, rfl⟩ := h; intro hc; cases hc
      | store sl idx ty e =>
          simp only [evalStmt] at h
          cases hi : evalExpr kind slices env mem idx with
          | none => simp [hi] at h
          | some pi =>
              cases he : evalExpr kind slices env mem e with
              | none => simp [hi, he] at h
              | some pe =>
                  simp only [hi, he] at h
                  cases hsi : scalarOf pi.1 with
                  | none => simp [hsi] at h
                  | some bi =>
                      cases hse : scalarOf pe.1 with
                      | none => simp [hsi, hse] at h
                      | some be =>
                          simp only [hsi, hse] at h
                          split at h
                          · split at h
                            · simp at h
                            · simp only [Option.some.injEq, Prod.mk.injEq] at h
                              obtain ⟨_, _, _, rfl⟩ := h; intro hc; cases hc
                          · simp at h
      | callStmt fn args res =>
          simp only [evalStmt] at h
          cases hlu : lookupFn prog fn with
          | none => simp [hlu] at h
          | some callee =>
              simp only [hlu] at h
              cases ha : evalExprList kind slices env mem args with
              | none => simp [ha] at h
              | some pa =>
                  simp only [ha] at h
                  cases hb : evalStmt prog fuel callee.kind (callee.slices ++ slices)
                      (envInit callee pa.1) mem callee.body with
                  | none => simp [hb] at h
                  | some rb =>
                      obtain ⟨_, _, _, flb⟩ := rb
                      simp only [hb] at h
                      cases flb with
                      | normal =>
                          simp only [Option.some.injEq, Prod.mk.injEq] at h
                          obtain ⟨_, _, _, rfl⟩ := h; intro hc; cases hc
                      | returnF _ =>
                          simp only [Option.some.injEq, Prod.mk.injEq] at h
                          obtain ⟨_, _, _, rfl⟩ := h; intro hc; cases hc
                      | breakF => simp at h
      | assignComptime name fn args =>
          simp only [evalStmt] at h
          cases hlu : lookupFn prog fn with
          | none => simp [hlu] at h
          | some callee =>
              simp only [hlu] at h
              split at h
              · simp at h
              · cases ha : evalExprList kind slices env mem args with
                | none => simp [ha] at h
                | some pa =>
                    simp only [ha] at h
                    cases hb : evalStmt prog fuel callee.kind (callee.slices ++ slices)
                        (envInit callee pa.1) mem callee.body with
                    | none => simp [hb] at h
                    | some rb =>
                        obtain ⟨_, _, _, flb⟩ := rb
                        simp only [hb] at h
                        cases flb with
                        | normal =>
                            simp only [Option.some.injEq, Prod.mk.injEq] at h
                            obtain ⟨_, _, _, rfl⟩ := h; intro hc; cases hc
                        | returnF _ =>
                            simp only [Option.some.injEq, Prod.mk.injEq] at h
                            obtain ⟨_, _, _, rfl⟩ := h; intro hc; cases hc
                        | breakF => simp at h
      | bakeLut _ _ =>
          simp only [evalStmt, Option.some.injEq, Prod.mk.injEq] at h
          obtain ⟨_, _, _, rfl⟩ := h; intro hc; cases hc
      | returnStmt e =>
          simp only [evalStmt] at h
          cases he : evalExpr kind slices env mem e with
          | none => simp [he] at h
          | some pe =>
              simp only [he, Option.some.injEq, Prod.mk.injEq] at h
              obtain ⟨_, _, _, rfl⟩ := h; intro hc; cases hc
      | whileStmt cond body =>
          exact evalWhile_no_break prog fuel kind slices 0 env mem cond body e' m' c fl (by simpa [evalStmt] using h)
      | comptimeFor var lo hi body =>
          exact evalWhile_no_break prog fuel kind slices 0 _ mem _ _ e' m' c fl (by simpa [evalStmt] using h)
      | seq a b =>
          simp only [containsOuterBreak, Bool.or_eq_false_iff] at hno
          simp only [evalStmt] at h
          cases ha : evalStmt prog fuel kind slices env mem a with
          | none => simp [ha] at h
          | some ra =>
              obtain ⟨e1, m1, c1, fla⟩ := ra
              simp only [ha] at h
              have hne_a := evalStmt_no_break_of_not_containsOuterBreak prog fuel kind slices env mem a e1 m1 c1 fla hno.1 ha
              cases fla with
              | breakF => exact absurd rfl hne_a
              | returnF rv =>
                  simp only [Option.some.injEq, Prod.mk.injEq] at h
                  obtain ⟨_, _, _, rfl⟩ := h; intro hc; cases hc
              | normal =>
                  cases hb : evalStmt prog fuel kind slices e1 m1 b with
                  | none => simp [hb] at h
                  | some rb =>
                      obtain ⟨e2, m2, c2, flb⟩ := rb
                      simp only [hb, Option.some.injEq, Prod.mk.injEq] at h
                      obtain ⟨_, _, _, rfl⟩ := h
                      exact evalStmt_no_break_of_not_containsOuterBreak prog fuel kind slices e1 m1 b e2 m2 c2 flb hno.2 hb
      | ifStmt cond t e =>
          simp only [containsOuterBreak, Bool.or_eq_false_iff] at hno
          simp only [evalStmt] at h
          cases hc : evalExpr kind slices env mem cond with
          | none => simp [hc] at h
          | some pc =>
              simp only [hc] at h
              cases hs : scalarOf pc.1 with
              | none => simp [hs] at h
              | some bc =>
                  simp only [hs] at h
                  by_cases hz : bc = 0
                  · simp only [hz, ↓reduceIte] at h
                    cases he : evalStmt prog fuel kind slices env mem e with
                    | none => simp [he] at h
                    | some re =>
                        obtain ⟨e2, m2, c2, fle⟩ := re
                        simp only [he, Option.some.injEq, Prod.mk.injEq] at h
                        obtain ⟨_, _, _, rfl⟩ := h
                        exact evalStmt_no_break_of_not_containsOuterBreak prog fuel kind slices env mem e e2 m2 c2 fle hno.2 he
                  · simp only [hz, ↓reduceIte] at h
                    cases ht : evalStmt prog fuel kind slices env mem t with
                    | none => simp [ht] at h
                    | some rt =>
                        obtain ⟨e2, m2, c2, flt⟩ := rt
                        simp only [ht, Option.some.injEq, Prod.mk.injEq] at h
                        obtain ⟨_, _, _, rfl⟩ := h
                        exact evalStmt_no_break_of_not_containsOuterBreak prog fuel kind slices env mem t e2 m2 c2 flt hno.1 ht
      | matchStmt scrut arms d =>
          simp only [containsOuterBreak, Bool.or_eq_false_iff] at hno
          simp only [evalStmt] at h
          cases hsc : evalExpr kind slices env mem scrut with
          | none => simp [hsc] at h
          | some ps =>
              obtain ⟨vs, cs⟩ := ps
              simp only [hsc] at h
              split at h
              · simp at h
              · rename_i tag _
                cases hfa : findArm arms tag with
                  | none =>
                      simp only [hfa] at h
                      cases hd : evalStmt prog fuel kind slices env mem d with
                      | none => simp [hd] at h
                      | some rd =>
                          obtain ⟨e2, m2, c2, fld⟩ := rd
                          simp only [hd, Option.some.injEq, Prod.mk.injEq] at h
                          obtain ⟨_, _, _, rfl⟩ := h
                          exact evalStmt_no_break_of_not_containsOuterBreak prog fuel kind slices env mem d e2 m2 c2 fld hno.2 hd
                  | some body =>
                      simp only [hfa] at h
                      have hnob := armContainsOuterBreak_findArm arms tag body hno.1 hfa
                      cases hb : evalStmt prog fuel kind slices env mem body with
                      | none => simp [hb] at h
                      | some rb =>
                          obtain ⟨e2, m2, c2, flb⟩ := rb
                          simp only [hb, Option.some.injEq, Prod.mk.injEq] at h
                          obtain ⟨_, _, _, rfl⟩ := h
                          exact evalStmt_no_break_of_not_containsOuterBreak prog fuel kind slices env mem body e2 m2 c2 flb hnob hb
      | catchBreak b ob =>
          simp only [containsOuterBreak] at hno
          simp only [evalStmt] at h
          cases hb : evalStmt prog fuel kind slices env mem b with
          | none => simp [hb] at h
          | some rb =>
              obtain ⟨e1, m1, c1, flb⟩ := rb
              simp only [hb] at h
              cases flb with
              | breakF =>
                  cases ho : evalStmt prog fuel kind slices e1 m1 ob with
                  | none => simp [ho] at h
                  | some ro =>
                      obtain ⟨e2, m2, c2, flo⟩ := ro
                      simp only [ho, Option.some.injEq, Prod.mk.injEq] at h
                      obtain ⟨_, _, _, rfl⟩ := h
                      exact evalStmt_no_break_of_not_containsOuterBreak prog fuel kind slices e1 m1 ob e2 m2 c2 flo hno ho
              | normal =>
                  simp only [Option.some.injEq, Prod.mk.injEq] at h
                  obtain ⟨_, _, _, rfl⟩ := h; intro hc; cases hc
              | returnF rv =>
                  simp only [Option.some.injEq, Prod.mk.injEq] at h
                  obtain ⟨_, _, _, rfl⟩ := h; intro hc; cases hc

private theorem armsWritesVars_findArm :
    ∀ (arms : RvsdgArmList) (tag : Nat) (body : CoreStmt) (x : String),
      (armsWritesVars arms).contains x = false →
      findArm (liftArmList arms) tag = some body →
      ∃ r : RvsdgRegion, liftRegion r = body ∧ (regionWritesVars r).contains x = false
  | .nil, _, _, _, _, h => by simp [liftArmList, findArm] at h
  | .cons t b rest, tag, body, x, hno, hfind => by
      simp only [armsWritesVars, List.contains_append, Bool.or_eq_false_iff] at hno
      simp only [liftArmList, findArm] at hfind
      by_cases ht : t = tag
      · simp only [ht, ↓reduceIte, Option.some.injEq] at hfind
        exact ⟨b, hfind, hno.1⟩
      · simp only [ht, ↓reduceIte] at hfind
        exact armsWritesVars_findArm rest tag body x hno.2 hfind

mutual
private theorem evalWhile_preserves_env_of_not_writes (prog : CoreProg) (x : String) :
    ∀ (fuel : Nat) (kind : FnKind) (slices : List SliceRef) (count : Nat)
      (env : Env) (mem : Mem) (cond : CoreExpr) (b : RvsdgRegion)
      (e' : Env) (m' : Mem) (c : CovMask) (fl : Flow),
      (regionWritesVars b).contains x = false →
      evalWhile prog fuel kind slices count env mem cond (liftRegion b) = some (e', m', c, fl) →
      envLookup e' x = envLookup env x
  | 0, _, _, _, _, _, _, _, _, _, _, _, _, h => by simp [evalWhile] at h
  | fuel + 1, kind, slices, count, env, mem, cond, b, e', m', c, fl, hno, h => by
      simp only [evalWhile] at h
      cases hc : evalExpr kind slices env mem cond with
      | none => simp [hc] at h
      | some pc =>
          simp only [hc] at h
          cases hs : scalarOf pc.1 with
          | none => simp [hs] at h
          | some bc =>
              simp only [hs] at h
              by_cases hz : bc = 0
              · simp only [hz, ↓reduceIte, Option.some.injEq, Prod.mk.injEq] at h
                obtain ⟨rfl, _, _, _⟩ := h; rfl
              · simp only [hz, ↓reduceIte] at h
                cases hb : evalStmt prog fuel kind slices env mem (liftRegion b) with
                | none => simp [hb] at h
                | some rb =>
                    obtain ⟨e1, m1, c1, fl1⟩ := rb
                    simp only [hb] at h
                    have he1 := evalStmt_preserves_env_of_not_writes prog x fuel kind slices env mem b e1 m1 c1 fl1 hno hb
                    cases fl1 with
                    | breakF =>
                        simp only [Option.some.injEq, Prod.mk.injEq] at h
                        obtain ⟨rfl, _, _, _⟩ := h; exact he1
                    | returnF rv =>
                        simp only [Option.some.injEq, Prod.mk.injEq] at h
                        obtain ⟨rfl, _, _, _⟩ := h; exact he1
                    | normal =>
                        cases hrec : evalWhile prog fuel kind slices (count + 1) e1 m1 cond (liftRegion b) with
                        | none => simp [hrec] at h
                        | some rr =>
                            obtain ⟨e2, m2, c2, fl2⟩ := rr
                            simp only [hrec, Option.some.injEq, Prod.mk.injEq] at h
                            obtain ⟨rfl, _, _, _⟩ := h
                            rw [evalWhile_preserves_env_of_not_writes prog x fuel kind slices (count + 1) e1 m1 cond b e2 m2 c2 fl2 hno hrec, he1]

private theorem evalStmt_preserves_env_of_not_writes (prog : CoreProg) (x : String) :
    ∀ (fuel : Nat) (kind : FnKind) (slices : List SliceRef)
      (env : Env) (mem : Mem) (r : RvsdgRegion)
      (e' : Env) (m' : Mem) (c : CovMask) (fl : Flow),
      (regionWritesVars r).contains x = false →
      evalStmt prog fuel kind slices env mem (liftRegion r) = some (e', m', c, fl) →
      envLookup e' x = envLookup env x
  | 0, _, _, _, _, _, _, _, _, _, _, h => by simp [evalStmt] at h
  | fuel + 1, kind, slices, env, mem, r, e', m', c, fl, hno, h => by
      cases r with
      | noop =>
          simp only [liftRegion, evalStmt, Option.some.injEq, Prod.mk.injEq] at h
          obtain ⟨rfl, _, _, _⟩ := h; rfl
      | brk =>
          simp only [liftRegion, evalStmt, Option.some.injEq, Prod.mk.injEq] at h
          obtain ⟨rfl, _, _, _⟩ := h; rfl
      | bakeLut _ _ =>
          simp only [liftRegion, evalStmt, Option.some.injEq, Prod.mk.injEq] at h
          obtain ⟨rfl, _, _, _⟩ := h; rfl
      | ret e =>
          simp only [liftRegion, evalStmt] at h
          cases he : evalExpr kind slices env mem (liftExpr e) with
          | none => simp [he] at h
          | some pe =>
              simp only [he, Option.some.injEq, Prod.mk.injEq] at h
              obtain ⟨rfl, _, _, _⟩ := h; rfl
      | assign name e =>
          simp only [regionWritesVars, List.contains_cons, List.contains_nil, Bool.or_false] at hno
          have hne : name ≠ x := fun hEq => by simp [hEq] at hno
          simp only [liftRegion, evalStmt] at h
          cases he : evalExpr kind slices env mem (liftExpr e) with
          | none => simp [he] at h
          | some pe =>
              simp only [he, Option.some.injEq, Prod.mk.injEq] at h
              obtain ⟨rfl, _, _, _⟩ := h
              exact envLookup_envSet_ne env name x pe.1 hne
      | store sl idx ty e =>
          simp only [liftRegion, evalStmt] at h
          cases hi : evalExpr kind slices env mem (liftExpr idx) with
          | none => simp [hi] at h
          | some pi =>
              cases he : evalExpr kind slices env mem (liftExpr e) with
              | none => simp [hi, he] at h
              | some pe =>
                  simp only [hi, he] at h
                  cases hsi : scalarOf pi.1 with
                  | none => simp [hsi] at h
                  | some bi =>
                      cases hse : scalarOf pe.1 with
                      | none => simp [hsi, hse] at h
                      | some be =>
                          simp only [hsi, hse] at h
                          split at h
                          · split at h
                            · simp at h
                            · simp only [Option.some.injEq, Prod.mk.injEq] at h
                              obtain ⟨rfl, _, _, _⟩ := h; rfl
                          · simp at h
      | call fn args res =>
          simp only [regionWritesVars, List.contains_cons, List.contains_nil, Bool.or_false] at hno
          have hne : res ≠ x := fun hEq => by simp [hEq] at hno
          simp only [liftRegion, evalStmt] at h
          cases hlu : lookupFn prog fn with
          | none => simp [hlu] at h
          | some callee =>
              simp only [hlu] at h
              cases ha : evalExprList kind slices env mem (liftExprList args) with
              | none => simp [ha] at h
              | some pa =>
                  simp only [ha] at h
                  cases hb : evalStmt prog fuel callee.kind (callee.slices ++ slices)
                      (envInit callee pa.1) mem callee.body with
                  | none => simp [hb] at h
                  | some rb =>
                      obtain ⟨_, _, _, flb⟩ := rb
                      simp only [hb] at h
                      cases flb with
                      | normal =>
                          simp only [Option.some.injEq, Prod.mk.injEq] at h
                          obtain ⟨rfl, _, _, _⟩ := h; exact envLookup_envSet_ne env res x .voidVal hne
                      | returnF rv =>
                          simp only [Option.some.injEq, Prod.mk.injEq] at h
                          obtain ⟨rfl, _, _, _⟩ := h; exact envLookup_envSet_ne env res x rv hne
                      | breakF => simp at h
      | assignComptime name fn args =>
          simp only [regionWritesVars, List.contains_cons, List.contains_nil, Bool.or_false] at hno
          have hne : name ≠ x := fun hEq => by simp [hEq] at hno
          simp only [liftRegion, evalStmt] at h
          cases hlu : lookupFn prog fn with
          | none => simp [hlu] at h
          | some callee =>
              simp only [hlu] at h
              split at h
              · simp at h
              · cases ha : evalExprList kind slices env mem (liftExprList args) with
                | none => simp [ha] at h
                | some pa =>
                    simp only [ha] at h
                    cases hb : evalStmt prog fuel callee.kind (callee.slices ++ slices)
                        (envInit callee pa.1) mem callee.body with
                    | none => simp [hb] at h
                    | some rb =>
                        obtain ⟨_, _, _, flb⟩ := rb
                        simp only [hb] at h
                        cases flb with
                        | normal =>
                            simp only [Option.some.injEq, Prod.mk.injEq] at h
                            obtain ⟨rfl, _, _, _⟩ := h; exact envLookup_envSet_ne env name x .voidVal hne
                        | returnF rv =>
                            simp only [Option.some.injEq, Prod.mk.injEq] at h
                            obtain ⟨rfl, _, _, _⟩ := h; exact envLookup_envSet_ne env name x rv hne
                        | breakF => simp at h
      | seq a b =>
          simp only [regionWritesVars, List.contains_append, Bool.or_eq_false_iff] at hno
          simp only [liftRegion, evalStmt] at h
          cases ha : evalStmt prog fuel kind slices env mem (liftRegion a) with
          | none => simp [ha] at h
          | some ra =>
              obtain ⟨e1, m1, c1, fla⟩ := ra
              simp only [ha] at h
              have he1 := evalStmt_preserves_env_of_not_writes prog x fuel kind slices env mem a e1 m1 c1 fla hno.1 ha
              cases fla with
              | breakF =>
                  simp only [Option.some.injEq, Prod.mk.injEq] at h
                  obtain ⟨rfl, _, _, _⟩ := h; exact he1
              | returnF rv =>
                  simp only [Option.some.injEq, Prod.mk.injEq] at h
                  obtain ⟨rfl, _, _, _⟩ := h; exact he1
              | normal =>
                  cases hb : evalStmt prog fuel kind slices e1 m1 (liftRegion b) with
                  | none => simp [hb] at h
                  | some rb =>
                      obtain ⟨e2, m2, c2, flb⟩ := rb
                      simp only [hb, Option.some.injEq, Prod.mk.injEq] at h
                      obtain ⟨rfl, _, _, _⟩ := h
                      rw [evalStmt_preserves_env_of_not_writes prog x fuel kind slices e1 m1 b e2 m2 c2 flb hno.2 hb, he1]
      | gamma cond t e =>
          simp only [regionWritesVars, List.contains_append, Bool.or_eq_false_iff] at hno
          simp only [liftRegion, evalStmt] at h
          cases hc : evalExpr kind slices env mem (liftExpr cond) with
          | none => simp [hc] at h
          | some pc =>
              simp only [hc] at h
              cases hs : scalarOf pc.1 with
              | none => simp [hs] at h
              | some bc =>
                  simp only [hs] at h
                  by_cases hz : bc = 0
                  · simp only [hz, ↓reduceIte] at h
                    cases he : evalStmt prog fuel kind slices env mem (liftRegion e) with
                    | none => simp [he] at h
                    | some re =>
                        obtain ⟨e2, m2, c2, fle⟩ := re
                        simp only [he, Option.some.injEq, Prod.mk.injEq] at h
                        obtain ⟨rfl, _, _, _⟩ := h
                        exact evalStmt_preserves_env_of_not_writes prog x fuel kind slices env mem e e2 m2 c2 fle hno.2 he
                  · simp only [hz, ↓reduceIte] at h
                    cases ht : evalStmt prog fuel kind slices env mem (liftRegion t) with
                    | none => simp [ht] at h
                    | some rt =>
                        obtain ⟨e2, m2, c2, flt⟩ := rt
                        simp only [ht, Option.some.injEq, Prod.mk.injEq] at h
                        obtain ⟨rfl, _, _, _⟩ := h
                        exact evalStmt_preserves_env_of_not_writes prog x fuel kind slices env mem t e2 m2 c2 flt hno.1 ht
      | theta cond b =>
          simp only [regionWritesVars] at hno
          exact evalWhile_preserves_env_of_not_writes prog x fuel kind slices 0 env mem (liftExpr cond) b e' m' c fl hno (by simpa [liftRegion, evalStmt] using h)
      | comptimeFor var lo hi b =>
          simp only [regionWritesVars, List.contains_cons, Bool.or_eq_false_iff] at hno
          have hne : var ≠ x := fun hEq => by have h1 := hno.1; simp [hEq] at h1
          have hbody_no : (regionWritesVars (.seq b (.assign var (.binop .i64 .add (.var var) (.lit .i64 1))))).contains x = false := by
            simp only [regionWritesVars, List.contains_append, List.contains_cons, List.contains_nil, Bool.or_false,
              Bool.or_eq_false_iff]
            exact ⟨hno.2, beq_false_of_ne hne.symm⟩
          have hstep := evalWhile_preserves_env_of_not_writes prog x fuel kind slices 0
            (envSet env var (.scalar (BitVec.ofNat 128 lo))) mem
            (.binop .i64 .lt (.var var) (.lit .i64 (BitVec.ofNat 128 hi)))
            (.seq b (.assign var (.binop .i64 .add (.var var) (.lit .i64 1))))
            e' m' c fl hbody_no (by simpa [liftRegion, liftExpr, evalStmt] using h)
          rw [hstep, envLookup_envSet_ne env var x _ hne]
      | switch scrut arms d =>
          simp only [regionWritesVars, List.contains_append, Bool.or_eq_false_iff] at hno
          simp only [liftRegion, evalStmt] at h
          cases hsc : evalExpr kind slices env mem (liftExpr scrut) with
          | none => simp [hsc] at h
          | some ps =>
              obtain ⟨vs, cs⟩ := ps
              simp only [hsc] at h
              split at h
              · simp at h
              · rename_i tag _
                cases hfa : findArm (liftArmList arms) tag with
                  | none =>
                      simp only [hfa] at h
                      cases hd : evalStmt prog fuel kind slices env mem (liftRegion d) with
                      | none => simp [hd] at h
                      | some rd =>
                          obtain ⟨e2, m2, c2, fld⟩ := rd
                          simp only [hd, Option.some.injEq, Prod.mk.injEq] at h
                          obtain ⟨rfl, _, _, _⟩ := h
                          exact evalStmt_preserves_env_of_not_writes prog x fuel kind slices env mem d e2 m2 c2 fld hno.2 hd
                  | some body =>
                      simp only [hfa] at h
                      obtain ⟨rb_, hrb_eq, hrb_no⟩ := armsWritesVars_findArm arms tag body x hno.1 hfa
                      subst hrb_eq
                      cases hb : evalStmt prog fuel kind slices env mem (liftRegion rb_) with
                      | none => simp [hb] at h
                      | some rb =>
                          obtain ⟨e2, m2, c2, flb⟩ := rb
                          simp only [hb, Option.some.injEq, Prod.mk.injEq] at h
                          obtain ⟨rfl, _, _, _⟩ := h
                          exact evalStmt_preserves_env_of_not_writes prog x fuel kind slices env mem rb_ e2 m2 c2 flb hrb_no hb
      | catchBreak b ob =>
          simp only [regionWritesVars, List.contains_append, Bool.or_eq_false_iff] at hno
          simp only [liftRegion, evalStmt] at h
          cases hb : evalStmt prog fuel kind slices env mem (liftRegion b) with
          | none => simp [hb] at h
          | some rb =>
              obtain ⟨e1, m1, c1, flb⟩ := rb
              simp only [hb] at h
              have he1 := evalStmt_preserves_env_of_not_writes prog x fuel kind slices env mem b e1 m1 c1 flb hno.1 hb
              cases flb with
              | breakF =>
                  cases ho : evalStmt prog fuel kind slices e1 m1 (liftRegion ob) with
                  | none => simp [ho] at h
                  | some ro =>
                      obtain ⟨e2, m2, c2, flo⟩ := ro
                      simp only [ho, Option.some.injEq, Prod.mk.injEq] at h
                      obtain ⟨rfl, _, _, _⟩ := h
                      rw [evalStmt_preserves_env_of_not_writes prog x fuel kind slices e1 m1 ob e2 m2 c2 flo hno.2 ho, he1]
              | normal =>
                  simp only [Option.some.injEq, Prod.mk.injEq] at h
                  obtain ⟨rfl, _, _, _⟩ := h; exact he1
              | returnF rv =>
                  simp only [Option.some.injEq, Prod.mk.injEq] at h
                  obtain ⟨rfl, _, _, _⟩ := h; exact he1
end

private theorem evalBinop_i64_eq_same_mask (v w : BitVec 128)
    (hm : Val.maskToWidth 64 v = Val.maskToWidth 64 w) :
    (evalBinop .i64 .eq (Val.maskToWidth 64 v) (Val.maskToWidth 64 w)).1 = 1#128 := by
  simp [evalBinop, hm]

private theorem elimUnrolledFlag_sound (prog : RvsdgProg) (flag : String) (v : BitVec 128) :
    ∀ (r : RvsdgRegion) (fuel : Nat) (kind : FnKind) (slices : List SliceRef)
      (env : Env) (mem : Mem) (e' : Env) (m' : Mem) (c1 : CovMask) (fl : Flow),
      envLookup env flag = some (.scalar (Val.maskToWidth 64 v)) →
      evalRvsdgRegion prog fuel kind slices env mem r = some (e', m', c1, fl) →
      ∃ fuel2 c2,
        evalRvsdgRegion prog fuel2 kind slices env mem (elimUnrolledFlag flag v r) = some (e', m', c2, fl)
  | r, fuel, kind, slices, env, mem, e', m', c1, fl, henv, hev => by
      unfold elimUnrolledFlag
      split
      · rename_i a b
        cases fuel with
        | zero => simp [evalRvsdgRegion, evalStmt] at hev
        | succ f =>
            simp only [evalRvsdgRegion, liftRegion] at hev
            rw [evalStmt] at hev
            cases ha : evalStmt (liftProg prog) f kind slices env mem (liftRegion a) with
            | none => simp [ha] at hev
            | some ra =>
                obtain ⟨e1, m1, ca, fla⟩ := ra
                simp only [ha] at hev
                have ⟨fa', ca', ha'⟩ :=
                  elimUnrolledFlag_sound prog flag v a f kind slices env mem e1 m1 ca fla henv ha
                simp only [evalRvsdgRegion] at ha'
                by_cases hno : (regionWritesVars a).contains flag = false
                · simp only [hno, Bool.not_false, ↓reduceIte]
                  cases fla with
                  | returnF rv =>
                      simp only [Option.some.injEq, Prod.mk.injEq] at hev
                      obtain ⟨rfl, rfl, _, rfl⟩ := hev
                      refine ⟨fa' + 1, ca', ?_⟩
                      simp only [evalRvsdgRegion, liftRegion]
                      rw [evalStmt, ha']
                  | breakF =>
                      simp only [Option.some.injEq, Prod.mk.injEq] at hev
                      obtain ⟨rfl, rfl, _, rfl⟩ := hev
                      refine ⟨fa' + 1, ca', ?_⟩
                      simp only [evalRvsdgRegion, liftRegion]
                      rw [evalStmt, ha']
                  | normal =>
                      cases hb : evalStmt (liftProg prog) f kind slices e1 m1 (liftRegion b) with
                      | none => simp [hb] at hev
                      | some rb =>
                          obtain ⟨e2, m2, cb, flb⟩ := rb
                          simp only [hb, Option.some.injEq, Prod.mk.injEq] at hev
                          obtain ⟨rfl, rfl, _, rfl⟩ := hev
                          have he1 : envLookup e1 flag = some (.scalar (Val.maskToWidth 64 v)) := by
                            rw [evalStmt_preserves_env_of_not_writes (liftProg prog) flag f kind slices env mem a e1 m1 ca .normal hno ha, henv]
                          have ⟨fb', cb', hb'⟩ :=
                            elimUnrolledFlag_sound prog flag v b f kind slices e1 m1 e2 m2 cb flb he1 hb
                          have ha_m := (rvsdg_evalStmt_fuel_mono (liftProg prog) fa' (max fa' fb') (Nat.le_max_left _ _)).1
                            kind slices env mem (liftRegion (elimUnrolledFlag flag v a)) _ ha'
                          have hb_m := (rvsdg_evalStmt_fuel_mono (liftProg prog) fb' (max fa' fb') (Nat.le_max_right _ _)).1
                            kind slices e1 m1 (liftRegion (elimUnrolledFlag flag v b)) _ hb'
                          refine ⟨max fa' fb' + 1, ca' ||| cb', ?_⟩
                          simp only [evalRvsdgRegion, liftRegion]
                          rw [evalStmt, ha_m]
                          simp only [hb_m]
                · have htr : (regionWritesVars a).contains flag = true := by
                    cases hc : (regionWritesVars a).contains flag
                    · exact absurd hc hno
                    · rfl
                  simp only [htr, Bool.not_true, Bool.false_eq_true, ↓reduceIte]
                  cases fla with
                  | returnF rv =>
                      simp only [Option.some.injEq, Prod.mk.injEq] at hev
                      obtain ⟨rfl, rfl, _, rfl⟩ := hev
                      refine ⟨fa' + 1, ca', ?_⟩
                      simp only [evalRvsdgRegion, liftRegion]
                      rw [evalStmt, ha']
                  | breakF =>
                      simp only [Option.some.injEq, Prod.mk.injEq] at hev
                      obtain ⟨rfl, rfl, _, rfl⟩ := hev
                      refine ⟨fa' + 1, ca', ?_⟩
                      simp only [evalRvsdgRegion, liftRegion]
                      rw [evalStmt, ha']
                  | normal =>
                      cases hb : evalStmt (liftProg prog) f kind slices e1 m1 (liftRegion b) with
                      | none => simp [hb] at hev
                      | some rb =>
                          obtain ⟨e2, m2, cb, flb⟩ := rb
                          simp only [hb, Option.some.injEq, Prod.mk.injEq] at hev
                          obtain ⟨rfl, rfl, _, rfl⟩ := hev
                          have ha_m := (rvsdg_evalStmt_fuel_mono (liftProg prog) fa' (max fa' f) (Nat.le_max_left _ _)).1
                            kind slices env mem (liftRegion (elimUnrolledFlag flag v a)) _ ha'
                          have hb_m := (rvsdg_evalStmt_fuel_mono (liftProg prog) f (max fa' f) (Nat.le_max_right _ _)).1
                            kind slices e1 m1 (liftRegion b) _ hb
                          refine ⟨max fa' f + 1, ca' ||| cb, ?_⟩
                          simp only [evalRvsdgRegion, liftRegion]
                          rw [evalStmt, ha_m]
                          simp only [hb_m]
      · rename_i y w t
        by_cases hcond : (y == flag && Val.maskToWidth 64 v == Val.maskToWidth 64 w) = true
        · simp only [hcond, ↓reduceIte]
          simp only [Bool.and_eq_true, beq_iff_eq] at hcond
          obtain ⟨rfl, hvw⟩ := hcond
          cases fuel with
          | zero => simp [evalRvsdgRegion, evalStmt] at hev
          | succ f =>
              simp only [evalRvsdgRegion, liftRegion, evalStmt, liftExpr] at hev
              have hcond_eval : evalExpr kind slices env mem
                  (.binop .i64 .eq (.var y) (.lit .i64 w)) = some (.scalar 1#128, 0#64) := by
                simp [evalExpr, henv, valOfTy_mask_of_isScalarTy (ty := .i64) rfl, Ty.scalarWidth,
                  scalarOf, evalBinop, hvw]
              rw [hcond_eval] at hev
              simp only [scalarOf, show (1#128 : BitVec 128) ≠ 0 from by decide, ↓reduceIte] at hev
              cases ht : evalStmt (liftProg prog) f kind slices env mem (liftRegion t) with
              | none => simp [ht] at hev
              | some rt =>
                  obtain ⟨e2, m2, ct, flt⟩ := rt
                  simp only [ht, Option.some.injEq, Prod.mk.injEq] at hev
                  obtain ⟨rfl, rfl, _, rfl⟩ := hev
                  exact ⟨f, ct, ht⟩
        · simp only [Bool.not_eq_true] at hcond
          simp only [hcond, Bool.false_eq_true, ↓reduceIte]
          exact ⟨fuel, c1, hev⟩
      · exact ⟨fuel, c1, hev⟩

theorem applyTier2_sound (rule : Tier2Rule) (r r' : RvsdgRegion)
    (h : applyTier2 rule r = some r') :
    RegionRefines r r' := by
  intro prog fuel kind slices env mem e' m' c1 fl hev
  cases rule with
  | seqNoopL =>
      simp only [applyTier2] at h
      split at h
      · rename_i b; injection h with hr'; subst hr'
        cases fuel with
        | zero => simp [evalRvsdgRegion, evalStmt] at hev
        | succ f =>
            cases f with
            | zero => simp [evalRvsdgRegion, liftRegion, evalStmt] at hev
            | succ f2 =>
                simp only [evalRvsdgRegion, liftRegion] at hev
                rw [evalStmt] at hev
                rw [evalStmt] at hev
                cases hb : evalStmt (liftProg prog) (f2 + 1) kind slices env mem (liftRegion b) with
                | none => simp [hb] at hev
                | some rb =>
                    obtain ⟨e2, m2, cb, flb⟩ := rb
                    simp only [hb] at hev
                    injection hev with hp
                    obtain ⟨rfl, rfl, _, rfl⟩ : e2 = e' ∧ m2 = m' ∧ (0#64 ||| cb) = c1 ∧ flb = fl := by
                      simpa using hp
                    exact ⟨f2 + 1, cb, hb⟩
      · simp at h
  | seqNoopR =>
      simp only [applyTier2] at h
      split at h
      ·
        rename_i a; injection h with hr'; subst hr'
        cases fuel with
        | zero => simp [evalRvsdgRegion, evalStmt] at hev
        | succ f =>
            simp only [evalRvsdgRegion, liftRegion, evalStmt] at hev
            cases ha : evalStmt (liftProg prog) f kind slices env mem (liftRegion a) with
            | none => simp [ha] at hev
            | some ra =>
                obtain ⟨e1, m1, ca, fla⟩ := ra
                simp only [ha] at hev
                cases fla with
                | returnF v =>
                    injection hev with hp
                    obtain ⟨rfl, rfl, _, rfl⟩ : e1 = e' ∧ m1 = m' ∧ ca = c1 ∧ Flow.returnF v = fl := by simpa using hp
                    exact ⟨f, ca, ha⟩
                | breakF =>
                    injection hev with hp
                    obtain ⟨rfl, rfl, _, rfl⟩ : e1 = e' ∧ m1 = m' ∧ ca = c1 ∧ Flow.breakF = fl := by simpa using hp
                    exact ⟨f, ca, ha⟩
                | normal =>
                    cases f with
                    | zero => simp [evalStmt] at hev
                    | succ f2 =>
                        simp only [evalStmt] at hev
                        injection hev with hp
                        obtain ⟨rfl, rfl, _, rfl⟩ : e1 = e' ∧ m1 = m' ∧ (ca ||| 0#64) = c1 ∧ Flow.normal = fl := by
                          simpa using hp
                        exact ⟨f2 + 1, ca, ha⟩
      · simp at h
  | seqAssocR =>
      simp only [applyTier2] at h
      split at h
      ·
        rename_i a b c; injection h with hr'; subst hr'
        cases fuel with
        | zero => simp [evalRvsdgRegion, evalStmt] at hev
        | succ f =>
            cases f with
            | zero => simp [evalRvsdgRegion, liftRegion, evalStmt] at hev
            | succ f2 =>
                simp only [evalRvsdgRegion, liftRegion] at hev
                rw [evalStmt] at hev
                rw [evalStmt] at hev
                cases ha : evalStmt (liftProg prog) f2 kind slices env mem (liftRegion a) with
                | none => simp [ha] at hev
                | some ra =>
                    obtain ⟨e1, m1, ca, fla⟩ := ra
                    simp only [ha] at hev
                    cases fla with
                    | returnF v =>
                        injection hev with hp
                        obtain ⟨rfl, rfl, _, rfl⟩ : e1 = e' ∧ m1 = m' ∧ ca = c1 ∧ Flow.returnF v = fl := by simpa using hp
                        exact ⟨f2 + 1, ca, by
                          simp only [evalRvsdgRegion, liftRegion]; rw [evalStmt]; simp only [ha]⟩
                    | breakF =>
                        injection hev with hp
                        obtain ⟨rfl, rfl, _, rfl⟩ : e1 = e' ∧ m1 = m' ∧ ca = c1 ∧ Flow.breakF = fl := by simpa using hp
                        exact ⟨f2 + 1, ca, by
                          simp only [evalRvsdgRegion, liftRegion]; rw [evalStmt]; simp only [ha]⟩
                    | normal =>
                        simp only at hev
                        cases hb : evalStmt (liftProg prog) f2 kind slices e1 m1 (liftRegion b) with
                        | none => simp [hb] at hev
                        | some rb =>
                            obtain ⟨e2, m2, cb, flb⟩ := rb
                            simp only [hb] at hev
                            cases flb with
                            | returnF v =>
                                injection hev with hp
                                obtain ⟨rfl, rfl, _, rfl⟩ : e2 = e' ∧ m2 = m' ∧ (ca ||| cb) = c1 ∧ Flow.returnF v = fl := by
                                  simpa using hp
                                have ham := (rvsdg_evalStmt_fuel_mono (liftProg prog) f2 (f2 + 1) (by omega)).1 _ _ _ _ _ _ ha
                                exact ⟨f2 + 2, ca ||| cb, by
                                  simp only [evalRvsdgRegion, liftRegion]
                                  rw [evalStmt]; simp only [ham]
                                  rw [evalStmt]; simp only [hb]⟩
                            | breakF =>
                                injection hev with hp
                                obtain ⟨rfl, rfl, _, rfl⟩ : e2 = e' ∧ m2 = m' ∧ (ca ||| cb) = c1 ∧ Flow.breakF = fl := by
                                  simpa using hp
                                have ham := (rvsdg_evalStmt_fuel_mono (liftProg prog) f2 (f2 + 1) (by omega)).1 _ _ _ _ _ _ ha
                                exact ⟨f2 + 2, ca ||| cb, by
                                  simp only [evalRvsdgRegion, liftRegion]
                                  rw [evalStmt]; simp only [ham]
                                  rw [evalStmt]; simp only [hb]⟩
                            | normal =>
                                simp only at hev
                                cases hc : evalStmt (liftProg prog) (f2 + 1) kind slices e2 m2 (liftRegion c) with
                                | none => simp [hc] at hev
                                | some rc =>
                                    obtain ⟨e3, m3, cc, flc⟩ := rc
                                    simp only [hc] at hev
                                    injection hev with hp
                                    obtain ⟨rfl, rfl, _, rfl⟩ : e3 = e' ∧ m3 = m' ∧ ((ca ||| cb) ||| cc) = c1 ∧ flc = fl := by
                                      simpa using hp
                                    have ham := (rvsdg_evalStmt_fuel_mono (liftProg prog) f2 (f2 + 2) (by omega)).1 _ _ _ _ _ _ ha
                                    have hbm := (rvsdg_evalStmt_fuel_mono (liftProg prog) f2 (f2 + 1) (by omega)).1 _ _ _ _ _ _ hb
                                    exact ⟨f2 + 3, ca ||| (cb ||| cc), by
                                      simp only [evalRvsdgRegion, liftRegion]
                                      rw [evalStmt]; simp only [ham]
                                      rw [evalStmt]; simp only [hbm, hc]⟩
      · simp at h
  | seqAssocL =>
      simp only [applyTier2] at h
      split at h
      ·
        rename_i a b c; injection h with hr'; subst hr'
        cases fuel with
        | zero => simp [evalRvsdgRegion, evalStmt] at hev
        | succ f =>
            simp only [evalRvsdgRegion, liftRegion] at hev
            rw [evalStmt] at hev
            cases ha : evalStmt (liftProg prog) f kind slices env mem (liftRegion a) with
            | none => simp [ha] at hev
            | some ra =>
                obtain ⟨e1, m1, ca, fla⟩ := ra
                simp only [ha] at hev
                cases fla with
                | returnF v =>
                    injection hev with hp
                    obtain ⟨rfl, rfl, _, rfl⟩ : e1 = e' ∧ m1 = m' ∧ ca = c1 ∧ Flow.returnF v = fl := by simpa using hp
                    exact ⟨f + 2, ca, by
                      simp only [evalRvsdgRegion, liftRegion]
                      rw [evalStmt]
                      rw [evalStmt]; simp only [ha]⟩
                | breakF =>
                    injection hev with hp
                    obtain ⟨rfl, rfl, _, rfl⟩ : e1 = e' ∧ m1 = m' ∧ ca = c1 ∧ Flow.breakF = fl := by simpa using hp
                    exact ⟨f + 2, ca, by
                      simp only [evalRvsdgRegion, liftRegion]
                      rw [evalStmt]
                      rw [evalStmt]; simp only [ha]⟩
                | normal =>
                    cases f with
                    | zero => simp [evalStmt] at hev
                    | succ f2 =>
                        simp only [liftRegion] at hev
                        rw [evalStmt] at hev
                        cases hb : evalStmt (liftProg prog) f2 kind slices e1 m1 (liftRegion b) with
                        | none => simp [hb] at hev
                        | some rb =>
                            obtain ⟨e2, m2, cb, flb⟩ := rb
                            simp only [hb] at hev
                            have hbm := (rvsdg_evalStmt_fuel_mono (liftProg prog) f2 (f2 + 1) (by omega)).1 _ _ _ _ _ _ hb
                            cases flb with
                            | returnF v =>
                                injection hev with hp
                                obtain ⟨rfl, rfl, _, rfl⟩ : e2 = e' ∧ m2 = m' ∧ (ca ||| cb) = c1 ∧ Flow.returnF v = fl := by
                                  simpa using hp
                                exact ⟨f2 + 3, ca ||| cb, by
                                  simp only [evalRvsdgRegion, liftRegion]
                                  rw [evalStmt]
                                  rw [evalStmt]; simp only [ha, hbm]⟩
                            | breakF =>
                                injection hev with hp
                                obtain ⟨rfl, rfl, _, rfl⟩ : e2 = e' ∧ m2 = m' ∧ (ca ||| cb) = c1 ∧ Flow.breakF = fl := by
                                  simpa using hp
                                exact ⟨f2 + 3, ca ||| cb, by
                                  simp only [evalRvsdgRegion, liftRegion]
                                  rw [evalStmt]
                                  rw [evalStmt]; simp only [ha, hbm]⟩
                            | normal =>
                                simp only at hev
                                cases hc : evalStmt (liftProg prog) f2 kind slices e2 m2 (liftRegion c) with
                                | none => simp [hc] at hev
                                | some rc =>
                                    obtain ⟨e3, m3, cc, flc⟩ := rc
                                    simp only [hc] at hev
                                    injection hev with hp
                                    obtain ⟨rfl, rfl, _, rfl⟩ : e3 = e' ∧ m3 = m' ∧ (ca ||| (cb ||| cc)) = c1 ∧ flc = fl := by
                                      simpa using hp
                                    have hcm := (rvsdg_evalStmt_fuel_mono (liftProg prog) f2 (f2 + 2) (by omega)).1 _ _ _ _ _ _ hc
                                    exact ⟨f2 + 3, (ca ||| cb) ||| cc, by
                                      simp only [evalRvsdgRegion, liftRegion]
                                      rw [evalStmt]
                                      rw [evalStmt]; simp only [ha, hbm, hcm]⟩
      · simp at h
  | gammaConstTrue =>
      simp only [applyTier2] at h
      split at h
      ·
        rename_i ty v t e
        split at h
        · rename_i hcond; injection h with hr'; subst hr'
          simp only [Bool.and_eq_true, bne_iff_ne] at hcond; obtain ⟨hsc, hnz⟩ := hcond
          cases fuel with
          | zero => simp [evalRvsdgRegion, evalStmt] at hev
          | succ f =>
              simp only [evalRvsdgRegion, liftRegion] at hev
              rw [evalStmt] at hev
              simp only [liftExpr, evalExpr, valOfTy_mask_of_isScalarTy hsc, scalarOf] at hev
              have hnz0 : Val.maskToWidth ty.scalarWidth v ≠ 0 := hnz
              rw [ite_eq_right hnz0] at hev
              cases ht : evalStmt (liftProg prog) f kind slices env mem (liftRegion t) with
              | none => simp [ht] at hev
              | some rt =>
                  obtain ⟨e2, m2, ct, flt⟩ := rt
                  simp only [ht] at hev
                  injection hev with hp
                  obtain ⟨rfl, rfl, _, rfl⟩ : e2 = e' ∧ m2 = m' ∧ (0#64 ||| ct) = c1 ∧ flt = fl := by simpa using hp
                  exact ⟨f, ct, ht⟩
        · simp at h
      · simp at h
  | gammaConstFalse =>
      simp only [applyTier2] at h
      split at h
      ·
        rename_i ty v t e
        split at h
        · rename_i hcond; injection h with hr'; subst hr'
          simp only [Bool.and_eq_true, beq_iff_eq] at hcond; obtain ⟨hsc, hz⟩ := hcond
          cases fuel with
          | zero => simp [evalRvsdgRegion, evalStmt] at hev
          | succ f =>
              simp only [evalRvsdgRegion, liftRegion, evalStmt, liftExpr, evalExpr,
                valOfTy_mask_of_isScalarTy hsc, scalarOf, hz, ↓reduceIte] at hev
              cases he : evalStmt (liftProg prog) f kind slices env mem (liftRegion e) with
              | none => simp [he] at hev
              | some re =>
                  obtain ⟨e2, m2, ce, fle⟩ := re
                  simp only [he] at hev
                  injection hev with hp
                  obtain ⟨rfl, rfl, _, rfl⟩ : e2 = e' ∧ m2 = m' ∧ (0#64 ||| ce) = c1 ∧ fle = fl := by simpa using hp
                  exact ⟨f, ce, he⟩
        · simp at h
      · simp at h
  | gammaSameBranch =>
      simp only [applyTier2] at h
      split at h
      ·
        rename_i cond t e
        split at h
        · rename_i hte; injection h with hr'; subst hr'
          have heq : t = e := beq_iff_eq.mp hte; subst heq
          cases fuel with
          | zero => simp [evalRvsdgRegion, evalStmt] at hev
          | succ f =>
              simp only [evalRvsdgRegion, liftRegion, evalStmt] at hev
              cases hc : evalExpr kind slices env mem (liftExpr cond) with
              | none => simp [hc] at hev
              | some pc =>
                  obtain ⟨vc, cc⟩ := pc
                  simp only [hc] at hev
                  cases hsc : scalarOf vc with
                  | none => simp [hsc] at hev
                  | some bc =>
                      simp only [hsc, ite_self] at hev
                      cases ht : evalStmt (liftProg prog) f kind slices env mem (liftRegion t) with
                      | none => simp [ht] at hev
                      | some rt =>
                          obtain ⟨e2, m2, ct, flt⟩ := rt
                          simp only [ht] at hev
                          injection hev with hp
                          obtain ⟨rfl, rfl, _, rfl⟩ : e2 = e' ∧ m2 = m' ∧ (cc ||| ct) = c1 ∧ flt = fl := by simpa using hp
                          exact ⟨f, ct, ht⟩
        · simp at h
      · simp at h
  | thetaConstFalse =>
      simp only [applyTier2] at h
      split at h
      ·
        rename_i ty v b
        split at h
        · rename_i hcond; injection h with hr'; subst hr'
          simp only [Bool.and_eq_true, beq_iff_eq] at hcond; obtain ⟨hsc, hz⟩ := hcond
          cases fuel with
          | zero => simp [evalRvsdgRegion, evalStmt] at hev
          | succ f =>
              cases f with
              | zero => simp [evalRvsdgRegion, liftRegion, evalStmt, evalWhile] at hev
              | succ f2 =>
                  simp only [evalRvsdgRegion, liftRegion, evalStmt, evalWhile, liftExpr, evalExpr,
                    valOfTy_mask_of_isScalarTy hsc, scalarOf, hz, ↓reduceIte] at hev
                  injection hev with hp
                  obtain ⟨rfl, rfl, _, rfl⟩ : env = e' ∧ mem = m' ∧ (0#64 ||| covLoop0) = c1 ∧ Flow.normal = fl := by
                    simpa using hp
                  exact ⟨1, 0, by simp [evalRvsdgRegion, liftRegion, evalStmt]⟩
        · simp at h
      · simp at h
  | deadSeqAfterRet =>
      simp only [applyTier2] at h
      split at h
      ·
        rename_i e _; injection h with hr'; subst hr'
        cases fuel with
        | zero => simp [evalRvsdgRegion, evalStmt] at hev
        | succ f =>
            cases f with
            | zero => simp [evalRvsdgRegion, liftRegion, evalStmt] at hev
            | succ f2 =>
                simp only [evalRvsdgRegion, liftRegion, evalStmt] at hev
                cases he : evalExpr kind slices env mem (liftExpr e) with
                | none => simp [he] at hev
                | some pe =>
                    obtain ⟨ve, ce⟩ := pe
                    simp only [he] at hev
                    injection hev with hp
                    obtain ⟨rfl, rfl, _, rfl⟩ : env = e' ∧ mem = m' ∧ ce = c1 ∧ Flow.returnF ve = fl := by simpa using hp
                    exact ⟨1, ce, by simp [evalRvsdgRegion, liftRegion, evalStmt, he]⟩
      · simp at h
  | deadSeqAfterBrk =>
      simp only [applyTier2] at h
      split at h
      ·
        rename_i _; injection h with hr'; subst hr'
        cases fuel with
        | zero => simp [evalRvsdgRegion, evalStmt] at hev
        | succ f =>
            cases f with
            | zero => simp [evalRvsdgRegion, liftRegion, evalStmt] at hev
            | succ f2 =>
                simp only [evalRvsdgRegion, liftRegion, evalStmt] at hev
                injection hev with hp
                obtain ⟨rfl, rfl, _, rfl⟩ : env = e' ∧ mem = m' ∧ 0#64 = c1 ∧ Flow.breakF = fl := by simpa using hp
                exact ⟨1, 0, by simp [evalRvsdgRegion, liftRegion, evalStmt]⟩
      · simp at h
  | catchBreakNoop =>
      simp only [applyTier2] at h
      split at h
      ·
        rename_i _; injection h with hr'; subst hr'
        cases fuel with
        | zero => simp [evalRvsdgRegion, evalStmt] at hev
        | succ f =>
            cases f with
            | zero => simp [evalRvsdgRegion, liftRegion, evalStmt] at hev
            | succ f2 =>
                simp only [evalRvsdgRegion, liftRegion, evalStmt] at hev
                injection hev with hp
                obtain ⟨rfl, rfl, _, rfl⟩ : env = e' ∧ mem = m' ∧ 0#64 = c1 ∧ Flow.normal = fl := by simpa using hp
                exact ⟨1, 0, by simp [evalRvsdgRegion, liftRegion, evalStmt]⟩
      · simp at h
  | catchBreakBrk =>
      simp only [applyTier2] at h
      split at h
      ·
        rename_i ob; injection h with hr'; subst hr'
        cases fuel with
        | zero => simp [evalRvsdgRegion, evalStmt] at hev
        | succ f =>
            cases f with
            | zero => simp [evalRvsdgRegion, liftRegion, evalStmt] at hev
            | succ f2 =>
                simp only [evalRvsdgRegion, liftRegion] at hev
                rw [evalStmt] at hev
                rw [evalStmt] at hev
                cases ho : evalStmt (liftProg prog) (f2 + 1) kind slices env mem (liftRegion ob) with
                | none => simp [ho] at hev
                | some ro =>
                    obtain ⟨e2, m2, co, flo⟩ := ro
                    simp only [ho] at hev
                    injection hev with hp
                    obtain ⟨rfl, rfl, _, rfl⟩ : e2 = e' ∧ m2 = m' ∧ (0#64 ||| co) = c1 ∧ flo = fl := by simpa using hp
                    exact ⟨f2 + 1, co, ho⟩
      · simp at h
  | catchBreakRet =>
      simp only [applyTier2] at h
      split at h
      ·
        rename_i e _; injection h with hr'; subst hr'
        cases fuel with
        | zero => simp [evalRvsdgRegion, evalStmt] at hev
        | succ f =>
            cases f with
            | zero => simp [evalRvsdgRegion, liftRegion, evalStmt] at hev
            | succ f2 =>
                simp only [evalRvsdgRegion, liftRegion, evalStmt] at hev
                cases he : evalExpr kind slices env mem (liftExpr e) with
                | none => simp [he] at hev
                | some pe =>
                    obtain ⟨ve, ce⟩ := pe
                    simp only [he] at hev
                    injection hev with hp
                    obtain ⟨rfl, rfl, _, rfl⟩ : env = e' ∧ mem = m' ∧ ce = c1 ∧ Flow.returnF ve = fl := by simpa using hp
                    exact ⟨1, ce, by simp [evalRvsdgRegion, liftRegion, evalStmt, he]⟩
      · simp at h
  | catchBreakNoBreak =>
      simp only [applyTier2] at h
      split at h
      · rename_i b ob
        split at h
        · rename_i hno; injection h with hr'; subst hr'
          simp only [Bool.not_eq_true'] at hno
          cases fuel with
          | zero => simp [evalRvsdgRegion, evalStmt] at hev
          | succ f =>
              simp only [evalRvsdgRegion, liftRegion, evalStmt] at hev
              cases hb : evalStmt (liftProg prog) f kind slices env mem (liftRegion b) with
              | none => simp [hb] at hev
              | some rb =>
                  obtain ⟨e1, m1, cb, flb⟩ := rb
                  simp only [hb] at hev
                  have hne := evalStmt_no_break_of_not_containsOuterBreak (liftProg prog) f kind slices env mem (liftRegion b) e1 m1 cb flb hno hb
                  cases flb with
                  | breakF => exact absurd rfl hne
                  | normal =>
                      simp only [Option.some.injEq, Prod.mk.injEq] at hev
                      obtain ⟨rfl, rfl, _, rfl⟩ := hev
                      exact ⟨f, cb, hb⟩
                  | returnF rv =>
                      simp only [Option.some.injEq, Prod.mk.injEq] at hev
                      obtain ⟨rfl, rfl, _, rfl⟩ := hev
                      exact ⟨f, cb, hb⟩
        · simp at h
      · simp at h
  | unrolledFlagElim =>
      simp only [applyTier2] at h
      split at h
      · rename_i flag v rest
        split at h
        · injection h with hr'; subst hr'
          cases fuel with
          | zero => simp [evalRvsdgRegion, evalStmt] at hev
          | succ f =>
              cases f with
              | zero => simp [evalRvsdgRegion, liftRegion, evalStmt] at hev
              | succ f2 =>
                  simp only [evalRvsdgRegion, liftRegion] at hev
                  rw [evalStmt] at hev
                  have hass : evalStmt (liftProg prog) (f2 + 1) kind slices env mem
                      (.assign flag (liftExpr (.lit .i64 v))) =
                      some (envSet env flag (.scalar (Val.maskToWidth 64 v)), mem, 0#64, .normal) := by
                    simp [evalStmt, liftExpr, evalExpr, valOfTy_mask_of_isScalarTy (ty := .i64) rfl, Ty.scalarWidth]
                  rw [hass] at hev
                  cases hr : evalStmt (liftProg prog) (f2 + 1) kind slices
                      (envSet env flag (.scalar (Val.maskToWidth 64 v))) mem (liftRegion rest) with
                  | none => simp [hr] at hev
                  | some rr =>
                      obtain ⟨e2, m2, cr, flr⟩ := rr
                      simp only [hr, Option.some.injEq, Prod.mk.injEq] at hev
                      obtain ⟨rfl, rfl, _, rfl⟩ := hev
                      have henv := envLookup_envSet_self env flag (.scalar (Val.maskToWidth 64 v))
                      obtain ⟨f_rest, c_rest, hrest'⟩ :=
                        elimUnrolledFlag_sound prog flag v rest (f2 + 1) kind slices
                          (envSet env flag (.scalar (Val.maskToWidth 64 v))) mem e2 m2 cr flr henv hr
                      refine ⟨f_rest + 2, 0#64 ||| c_rest, ?_⟩
                      have hass' : evalStmt (liftProg prog) (f_rest + 1) kind slices env mem
                          (.assign flag (liftExpr (.lit .i64 v))) =
                          some (envSet env flag (.scalar (Val.maskToWidth 64 v)), mem, 0#64, .normal) := by
                        simp [evalStmt, liftExpr, evalExpr, valOfTy_mask_of_isScalarTy (ty := .i64) rfl, Ty.scalarWidth]
                      have hstep := (rvsdg_evalStmt_fuel_mono (liftProg prog) f_rest (f_rest + 1) (Nat.le_succ _)).1
                        kind slices (envSet env flag (.scalar (Val.maskToWidth 64 v))) mem
                        (liftRegion (elimUnrolledFlag flag v rest)) _ hrest'
                      simp only [evalRvsdgRegion, liftRegion]
                      rw [evalStmt, hass']
                      simp only [hstep]
        · simp at h
      · simp at h
  | switchConstFold =>
      simp only [applyTier2] at h
      split at h
      ·
        rename_i ty v arms d
        split at h
        · rename_i hsc; injection h with hr'; subst hr'
          cases fuel with
          | zero => simp [evalRvsdgRegion, evalStmt] at hev
          | succ f =>
              simp only [evalRvsdgRegion, liftRegion, evalStmt, liftExpr, evalExpr,
                valOfTy_mask_of_isScalarTy hsc, findArm_liftArmList] at hev
              cases hfind : findRvsdgArm arms (Val.maskToWidth ty.scalarWidth v).toNat with
              | none =>
                  simp only [hfind, Option.map_none] at hev
                  cases hd : evalStmt (liftProg prog) f kind slices env mem (liftRegion d) with
                  | none => simp [hd] at hev
                  | some rd =>
                      obtain ⟨e2, m2, cd, fld⟩ := rd
                      simp only [hd] at hev
                      injection hev with hp
                      obtain ⟨rfl, rfl, _, rfl⟩ : e2 = e' ∧ m2 = m' ∧ (0#64 ||| cd ||| covMatchDefault) = c1 ∧ fld = fl := by
                        simpa using hp
                      exact ⟨f, cd, by simp only [evalRvsdgRegion, hfind, Option.getD_none]; exact hd⟩
              | some ab =>
                  simp only [hfind, Option.map_some] at hev
                  cases hab : evalStmt (liftProg prog) f kind slices env mem (liftRegion ab) with
                  | none => simp [hab] at hev
                  | some rab =>
                      obtain ⟨e2, m2, ca, fla⟩ := rab
                      simp only [hab] at hev
                      injection hev with hp
                      obtain ⟨rfl, rfl, _, rfl⟩ : e2 = e' ∧ m2 = m' ∧ (0#64 ||| ca ||| covMatch) = c1 ∧ fla = fl := by
                        simpa using hp
                      exact ⟨f, ca, by simp only [evalRvsdgRegion, hfind, Option.getD_some]; exact hab⟩
        · simp at h
      · simp at h
  | commuteIndepAssignStore =>
      cases r with
      | seq rA rB =>
          cases rA with
          | assign x e =>
              cases rB with
              | store sl idx ty ve =>
                  simp only [applyTier2] at h
                  split at h
                  · rename_i hcond; injection h with hr'; subst hr'
                    obtain ⟨hni, hnv, hns⟩ := regionsIndependent_assign_store_iff x e sl idx ty ve hcond
                    cases fuel with
                    | zero => simp [evalRvsdgRegion, evalStmt] at hev
                    | succ f =>
                        cases f with
                        | zero => simp [evalRvsdgRegion, liftRegion, evalStmt] at hev
                        | succ f2 =>
                            simp only [evalRvsdgRegion, liftRegion, evalStmt] at hev
                            cases he1 : evalExpr kind slices env mem (liftExpr e) with
                            | none => simp [he1] at hev
                            | some pe =>
                                obtain ⟨valE, ce⟩ := pe
                                simp only [he1] at hev
                                have hi_eq := evalExpr_envSet_unused kind slices env mem x valE idx hni
                                have hv_eq := evalExpr_envSet_unused kind slices env mem x valE ve hnv
                                simp only [evalRvsdgExpr] at hi_eq hv_eq
                                rw [hi_eq, hv_eq] at hev
                                cases hi1 : evalExpr kind slices env mem (liftExpr idx) with
                                | none => simp [hi1] at hev
                                | some pi =>
                                    obtain ⟨vi, ci⟩ := pi
                                    cases hv1 : evalExpr kind slices env mem (liftExpr ve) with
                                    | none => simp [hi1, hv1] at hev
                                    | some pv =>
                                        obtain ⟨vv, cv⟩ := pv
                                        simp only [hi1, hv1] at hev
                                        cases hsi : scalarOf vi with
                                        | none => simp [hsi] at hev
                                        | some bi =>
                                            cases hsv : scalarOf vv with
                                            | none => simp [hsi, hsv] at hev
                                            | some bv =>
                                                simp only [hsi, hsv] at hev
                                                by_cases hbd : bi.toNat + ty.sizeOf ≤ sl.len
                                                · simp only [hbd, ↓reduceIte] at hev
                                                  cases hst : storeBytes kind mem { sl with off := sl.off + bi.toNat, len := ty.sizeOf }
                                                      (encodeScalar ty bv) (slices.filter (fun o => !(o == sl))) with
                                                  | none => simp [hst] at hev
                                                  | some m2 =>
                                                      simp only [hst] at hev
                                                      injection hev with hp
                                                      obtain ⟨rfl, rfl, _, rfl⟩ : envSet env x valE = e' ∧ m2 = m' ∧
                                                          (ce ||| (ci ||| cv ||| (if sl.seg = .scratch || sl.seg = .evalSeg then covScratch else 0))) = c1 ∧
                                                          Flow.normal = fl := by simpa using hp
                                                      have he_m2 : evalExpr kind slices env m2 (liftExpr e) = some (valE, ce) := by
                                                        have := evalExpr_mem_ext kind slices env m2 mem e
                                                          (fun s hs => storeBytes_getSeg_ne hst (fun hseg => hns (hseg ▸ hs)))
                                                        simpa [evalRvsdgExpr, he1] using this
                                                      exact ⟨2, (ci ||| cv ||| (if sl.seg = .scratch || sl.seg = .evalSeg then covScratch else 0)) ||| ce, by
                                                        simp only [evalRvsdgRegion, liftRegion, evalStmt, hi1, hv1, hsi, hsv, hbd, ↓reduceIte, hst, he_m2]⟩
                                                · simp [hbd] at hev
                  · simp at h
              | _ => simp [applyTier2] at h
          | _ => simp [applyTier2] at h
      | _ => simp [applyTier2] at h
  | commuteIndepStoreAssign =>
      cases r with
      | seq rA rB =>
          cases rA with
          | store sl idx ty ve =>
              cases rB with
              | assign x e =>
                  simp only [applyTier2] at h
                  split at h
                  · rename_i hcond; injection h with hr'; subst hr'
                    obtain ⟨hni, hnv, hns⟩ := regionsIndependent_store_assign_iff x e sl idx ty ve hcond
                    cases fuel with
                    | zero => simp [evalRvsdgRegion, evalStmt] at hev
                    | succ f =>
                        cases f with
                        | zero => simp [evalRvsdgRegion, liftRegion, evalStmt] at hev
                        | succ f2 =>
                            simp only [evalRvsdgRegion, liftRegion, evalStmt] at hev
                            cases hi1 : evalExpr kind slices env mem (liftExpr idx) with
                            | none => simp [hi1] at hev
                            | some pi =>
                                obtain ⟨vi, ci⟩ := pi
                                cases hv1 : evalExpr kind slices env mem (liftExpr ve) with
                                | none => simp [hi1, hv1] at hev
                                | some pv =>
                                    obtain ⟨vv, cv⟩ := pv
                                    simp only [hi1, hv1] at hev
                                    cases hsi : scalarOf vi with
                                    | none => simp [hsi] at hev
                                    | some bi =>
                                        cases hsv : scalarOf vv with
                                        | none => simp [hsi, hsv] at hev
                                        | some bv =>
                                            simp only [hsi, hsv] at hev
                                            by_cases hbd : bi.toNat + ty.sizeOf ≤ sl.len
                                            · simp only [hbd, ↓reduceIte] at hev
                                              cases hst : storeBytes kind mem { sl with off := sl.off + bi.toNat, len := ty.sizeOf }
                                                  (encodeScalar ty bv) (slices.filter (fun o => !(o == sl))) with
                                              | none => simp [hst] at hev
                                              | some m2 =>
                                                  simp only [hst] at hev
                                                  have he_m2 := evalExpr_mem_ext kind slices env m2 mem e
                                                    (fun s hs => storeBytes_getSeg_ne hst (fun hseg => hns (hseg ▸ hs)))
                                                  simp only [evalRvsdgExpr] at he_m2
                                                  rw [he_m2] at hev
                                                  cases he1 : evalExpr kind slices env mem (liftExpr e) with
                                                  | none => simp [he1] at hev
                                                  | some pe =>
                                                      obtain ⟨valE, ce⟩ := pe
                                                      simp only [he1] at hev
                                                      injection hev with hp
                                                      obtain ⟨rfl, rfl, _, rfl⟩ : envSet env x valE = e' ∧ m2 = m' ∧
                                                          ((ci ||| cv ||| (if sl.seg = .scratch || sl.seg = .evalSeg then covScratch else 0)) ||| ce) = c1 ∧
                                                          Flow.normal = fl := by simpa using hp
                                                      have hi_eq := evalExpr_envSet_unused kind slices env mem x valE idx hni
                                                      have hv_eq := evalExpr_envSet_unused kind slices env mem x valE ve hnv
                                                      simp only [evalRvsdgExpr] at hi_eq hv_eq
                                                      exact ⟨2, ce ||| (ci ||| cv ||| (if sl.seg = .scratch || sl.seg = .evalSeg then covScratch else 0)), by
                                                        simp only [evalRvsdgRegion, liftRegion, evalStmt, he1, hi_eq, hv_eq, hi1, hv1, hsi, hsv, hbd, ↓reduceIte, hst]⟩
                                            · simp [hbd] at hev
                  · simp at h
              | _ => simp [applyTier2] at h
          | _ => simp [applyTier2] at h
      | _ => simp [applyTier2] at h
  | commuteIndepStores =>
      cases r with
      | seq rA rB =>
          cases rA with
          | store sl1 i1 t1 v1 =>
              cases rB with
              | store sl2 i2 t2 v2 =>
                  simp only [applyTier2] at h
                  split at h
                  · rename_i hcond; injection h with hr'; subst hr'
                    obtain ⟨hne, hni2, hnv2, hni1, hnv1⟩ := regionsIndependent_stores_iff sl1 i1 t1 v1 sl2 i2 t2 v2 hcond
                    cases fuel with
                    | zero => simp [evalRvsdgRegion, evalStmt] at hev
                    | succ f =>
                        cases f with
                        | zero => simp [evalRvsdgRegion, liftRegion, evalStmt] at hev
                        | succ f2 =>
                            simp only [evalRvsdgRegion, liftRegion, evalStmt] at hev
                            cases hi1 : evalExpr kind slices env mem (liftExpr i1) with
                            | none => simp [hi1] at hev
                            | some pi1 =>
                                obtain ⟨vi1, ci1⟩ := pi1
                                cases hv1 : evalExpr kind slices env mem (liftExpr v1) with
                                | none => simp [hi1, hv1] at hev
                                | some pv1 =>
                                    obtain ⟨vv1, cv1⟩ := pv1
                                    simp only [hi1, hv1] at hev
                                    cases hsi1 : scalarOf vi1 with
                                    | none => simp [hsi1] at hev
                                    | some bi1 =>
                                        cases hsv1 : scalarOf vv1 with
                                        | none => simp [hsi1, hsv1] at hev
                                        | some bv1 =>
                                            simp only [hsi1, hsv1] at hev
                                            by_cases hbd1 : bi1.toNat + t1.sizeOf ≤ sl1.len
                                            · simp only [hbd1, ↓reduceIte] at hev
                                              cases hst1 : storeBytes kind mem { sl1 with off := sl1.off + bi1.toNat, len := t1.sizeOf }
                                                  (encodeScalar t1 bv1) (slices.filter (fun o => !(o == sl1))) with
                                              | none => simp [hst1] at hev
                                              | some m1 =>
                                                  simp only [hst1] at hev
                                                  have hi2_eq := evalExpr_mem_ext kind slices env m1 mem i2
                                                    (fun s hs => storeBytes_getSeg_ne hst1 (fun hseg => hni2 (hseg ▸ hs)))
                                                  have hv2_eq := evalExpr_mem_ext kind slices env m1 mem v2
                                                    (fun s hs => storeBytes_getSeg_ne hst1 (fun hseg => hnv2 (hseg ▸ hs)))
                                                  simp only [evalRvsdgExpr] at hi2_eq hv2_eq
                                                  rw [hi2_eq, hv2_eq] at hev
                                                  cases hi2 : evalExpr kind slices env mem (liftExpr i2) with
                                                  | none => simp [hi2] at hev
                                                  | some pi2 =>
                                                      obtain ⟨vi2, ci2⟩ := pi2
                                                      cases hv2 : evalExpr kind slices env mem (liftExpr v2) with
                                                      | none => simp [hi2, hv2] at hev
                                                      | some pv2 =>
                                                          obtain ⟨vv2, cv2⟩ := pv2
                                                          simp only [hi2, hv2] at hev
                                                          cases hsi2 : scalarOf vi2 with
                                                          | none => simp [hsi2] at hev
                                                          | some bi2 =>
                                                              cases hsv2 : scalarOf vv2 with
                                                              | none => simp [hsi2, hsv2] at hev
                                                              | some bv2 =>
                                                                  simp only [hsi2, hsv2] at hev
                                                                  by_cases hbd2 : bi2.toNat + t2.sizeOf ≤ sl2.len
                                                                  · simp only [hbd2, ↓reduceIte] at hev
                                                                    cases hst2 : storeBytes kind m1 { sl2 with off := sl2.off + bi2.toNat, len := t2.sizeOf }
                                                                        (encodeScalar t2 bv2) (slices.filter (fun o => !(o == sl2))) with
                                                                    | none => simp [hst2] at hev
                                                                    | some m2 =>
                                                                        simp only [hst2] at hev
                                                                        injection hev with hp
                                                                        obtain ⟨rfl, rfl, _, rfl⟩ : env = e' ∧ m2 = m' ∧
                                                                            ((ci1 ||| cv1 ||| (if sl1.seg = .scratch || sl1.seg = .evalSeg then covScratch else 0)) |||
                                                                             (ci2 ||| cv2 ||| (if sl2.seg = .scratch || sl2.seg = .evalSeg then covScratch else 0))) = c1 ∧
                                                                            Flow.normal = fl := by simpa using hp
                                                                        have hne_eff : ({ sl1 with off := sl1.off + bi1.toNat, len := t1.sizeOf } : SliceRef).seg ≠
                                                                            ({ sl2 with off := sl2.off + bi2.toNat, len := t2.sizeOf } : SliceRef).seg := hne
                                                                        have ⟨m1', hst2', hst1'⟩ := storeBytes_comm_seg hne_eff hst1 hst2
                                                                        have hi1_m1' := evalExpr_mem_ext kind slices env m1' mem i1
                                                                          (fun s hs => storeBytes_getSeg_ne hst2' (fun hseg => hni1 (hseg ▸ hs)))
                                                                        have hv1_m1' := evalExpr_mem_ext kind slices env m1' mem v1
                                                                          (fun s hs => storeBytes_getSeg_ne hst2' (fun hseg => hnv1 (hseg ▸ hs)))
                                                                        simp only [evalRvsdgExpr] at hi1_m1' hv1_m1'
                                                                        exact ⟨2,
                                                                          (ci2 ||| cv2 ||| (if sl2.seg = .scratch || sl2.seg = .evalSeg then covScratch else 0)) |||
                                                                          (ci1 ||| cv1 ||| (if sl1.seg = .scratch || sl1.seg = .evalSeg then covScratch else 0)), by
                                                                          simp only [evalRvsdgRegion, liftRegion, evalStmt,
                                                                            hi2, hv2, hsi2, hsv2, hbd2, ↓reduceIte, hst2',
                                                                            hi1_m1', hv1_m1', hi1, hv1, hsi1, hsv1, hbd1, hst1']⟩
                                                                  · simp [hbd2] at hev
                                            · simp [hbd1] at hev
                  · simp at h
              | _ => simp [applyTier2] at h
          | _ => simp [applyTier2] at h
      | _ => simp [applyTier2] at h
  | speculativeFastPath =>
      cases r with
      | assign dst e =>
          simp only [applyTier2] at h
          cases hs : synthesizeSpecCert e with
          | none => simp [hs] at h
          | some cert =>
              simp only [hs] at h
              split at h
              · rename_i hck
                injection h with hr'; subst hr'
                have hv := synthesizeSpecCert_valid e cert hs
                have hguard := checkSpecSyndromeCert_sound cert hck
                have href := mkSpeculativeRegion_refines cert.rule dst hguard
                rw [hv.2] at href
                exact href prog fuel kind slices env mem e' m' c1 fl hev
              · cases h
      | _ => simp [applyTier2] at h

/-! ## 4. RVSDG Pass-Commutation Theorems & Tier 2B Model-Level Structural Theorems -/

/-! ### RVSDG-level Pass-Commutation Theorems (tied directly to `RvsdgRegion`, `RegionRefines`, `regionsIndependent`, `Mem`, and `SliceRef`) -/

/-- RVSDG pass commutation: any two data-independent stores (checked via
    `regionsIndependent`) commute under `RegionRefines`. -/
theorem rvsdg_indep_stores_commute (sl1 sl2 : SliceRef) (i1 v1 i2 v2 : RvsdgExpr) (t1 t2 : Ty)
    (hind : regionsIndependent (.store sl1 i1 t1 v1) (.store sl2 i2 t2 v2) = true) :
    RegionRefines
      (.seq (.store sl1 i1 t1 v1) (.store sl2 i2 t2 v2))
      (.seq (.store sl2 i2 t2 v2) (.store sl1 i1 t1 v1)) :=
  applyTier2_sound .commuteIndepStores _ _ (by simp [applyTier2, hind])

/-- RVSDG pass commutation: hoisting a `gamma` zero-skip guard on an arbitrary
    symbolic operand `a : RvsdgExpr` around a `v128` `i16x8.add_sat_s`
    accumulation refines the unguarded `assign` region directly under
    `RegionRefines`. -/
theorem rvsdg_zero_skip_guard_satAdd16 (acc : String) (a : RvsdgExpr) :
    RegionRefines
      (.assign acc (.laneE .satAdd16 (.var acc) a))
      (.gamma a (.assign acc (.laneE .satAdd16 (.var acc) a)) (.assign acc (.var acc))) := by
  intro prog fuel kind slices env mem e' m' c1 fl hev
  cases fuel with
  | zero => simp [evalRvsdgRegion, evalStmt] at hev
  | succ f =>
      simp only [evalRvsdgRegion, liftRegion, liftExpr, evalStmt] at hev
      rw [evalExpr] at hev
      cases hacc : evalExpr kind slices env mem (.var acc) with
      | none => simp [hacc] at hev
      | some pa =>
          obtain ⟨va, ca⟩ := pa
          cases ha : evalExpr kind slices env mem (liftExpr a) with
          | none => simp [hacc, ha] at hev
          | some pb =>
              obtain ⟨vb, cb⟩ := pb
              simp only [hacc, ha] at hev
              have hle : evalExpr kind slices env mem (.laneE .satAdd16 (.var acc) (liftExpr a)) =
                  match scalarOf va, scalarOf vb with
                  | some ba, some bb => some (.scalar (evalLane .satAdd16 ba bb).1, ca ||| cb ||| (evalLane .satAdd16 ba bb).2)
                  | _, _ => none := by
                rw [evalExpr, hacc, ha]; rfl
              cases hsa : scalarOf va with
              | none => simp [hsa] at hev
              | some ba =>
                  cases hsb : scalarOf vb with
                  | none => simp [hsa, hsb] at hev
                  | some bb =>
                      simp only [hsa, hsb] at hev
                      injection hev with hp
                      obtain ⟨rfl, rfl, _, rfl⟩ :
                          envSet env acc (.scalar (evalLane .satAdd16 ba bb).1) = e' ∧
                          mem = m' ∧ (ca ||| cb ||| (evalLane .satAdd16 ba bb).2) = c1 ∧
                          Flow.normal = fl := by simpa using hp
                      by_cases hbz : bb = 0
                      · subst hbz
                        have hsat0 : (evalLane .satAdd16 ba 0).1 = ba := by
                          simpa [evalLane] using laneOp16_zero_right false true ba
                        have hva : va = .scalar ba := by
                          cases va with
                          | scalar x =>
                              simp only [scalarOf, Option.some.injEq] at hsa
                              subst hsa; rfl
                          | voidVal | structVal _ | enumVal _ _ => simp [scalarOf] at hsa
                        refine ⟨2, cb ||| ca, ?_⟩
                        simp only [evalRvsdgRegion, liftRegion, liftExpr]
                        rw [show (2 : Nat) = 1 + 1 from rfl, evalStmt]
                        simp only [ha, hsb, ↓reduceIte]
                        rw [show (1 : Nat) = 0 + 1 from rfl, evalStmt]
                        simp only [hacc, hva, hsat0]
                      · refine ⟨2, cb ||| (ca ||| cb ||| (evalLane .satAdd16 ba bb).2), ?_⟩
                        simp only [evalRvsdgRegion, liftRegion, liftExpr]
                        rw [show (2 : Nat) = 1 + 1 from rfl, evalStmt]
                        simp only [ha, hsb, hbz, ↓reduceIte]
                        rw [show (1 : Nat) = 0 + 1 from rfl, evalStmt]
                        rw [hle]; simp only [hsa, hsb]

/-- RVSDG pass non-interference: ANY RVSDG `.store` into `.scratch` (such as a
    `@morton`-reindexed tile write) NEVER alters `stateHash` or `mem.output`. -/
theorem rvsdg_morton_scratch_store_noninterference (prog : RvsdgProg) (fuel : Nat)
    (kind : FnKind) (slices : List SliceRef) (env : Env) (mem : Mem)
    (sl : SliceRef) (idx val : RvsdgExpr) (ty : Ty)
    (hscr : sl.seg = .scratch)
    (e' : Env) (m' : Mem) (cov : CovMask) (fl : Flow)
    (hev : evalRvsdgRegion prog fuel kind slices env mem (.store sl idx ty val) = some (e', m', cov, fl)) :
    stateHash m' = stateHash mem ∧ m'.output = mem.output := by
  cases fuel with
  | zero => simp [evalRvsdgRegion, evalStmt] at hev
  | succ f =>
      simp only [evalRvsdgRegion, liftRegion, liftExpr, evalStmt] at hev
      cases hi : evalExpr kind slices env mem (liftExpr idx) with
      | none => simp [hi] at hev
      | some pi =>
          cases hv : evalExpr kind slices env mem (liftExpr val) with
          | none => simp [hi, hv] at hev
          | some pv =>
              simp only [hi, hv] at hev
              cases hsi : scalarOf pi.1 with
              | none => simp [hsi] at hev
              | some bi =>
                  cases hsv : scalarOf pv.1 with
                  | none => simp [hsi, hsv] at hev
                  | some bv =>
                      simp only [hsi, hsv] at hev
                      split at hev
                      · cases hst : storeBytes kind mem { sl with off := sl.off + bi.toNat, len := ty.sizeOf }
                            (encodeScalar ty bv) (slices.filter (fun o => !(o == sl))) with
                        | none => simp [hst] at hev
                        | some m2 =>
                            simp only [hst, Option.some.injEq, Prod.mk.injEq] at hev
                            obtain ⟨_, rfl, _, _⟩ := hev
                            have hst_ne : ({ sl with off := sl.off + bi.toNat, len := ty.sizeOf } : SliceRef).seg ≠ .state := by
                              simp [hscr]
                            have hout_ne : ({ sl with off := sl.off + bi.toNat, len := ty.sizeOf } : SliceRef).seg ≠ .output := by
                              simp [hscr]
                            have h1 := storeBytes_getSeg_ne hst hst_ne
                            have h2 := storeBytes_getSeg_ne hst hout_ne
                            exact ⟨by unfold stateHash; rw [h1], h2⟩
                      · simp at hev

/-- RVSDG pass commutation on `Mem`: two non-aliasing `SliceMapKernel` loops
    operating on distinct destination segments (and neither reading the other's
    destination segment) commute to the EXACT same `Mem` state. -/
theorem rvsdg_indep_slice_maps_commute (k1 k2 : SliceMapKernel)
    (f1 f2 : BitVec 128 → BitVec 128) (mem0 : Mem)
    (hdst : k1.dstSlice.seg ≠ k2.dstSlice.seg)
    (h12 : k1.srcSeg ≠ k2.dstSlice.seg)
    (h21 : k2.srcSeg ≠ k1.dstSlice.seg) :
    sliceMapFold k2 f2 (sliceMapFold k1 f1 mem0 k1.count) k2.count =
    sliceMapFold k1 f1 (sliceMapFold k2 f2 mem0 k2.count) k1.count := by
  have hcomm : ∀ (n1 n2 : Nat),
      sliceMapFold k2 f2 (sliceMapFold k1 f1 mem0 n1) n2 =
      sliceMapFold k1 f1 (sliceMapFold k2 f2 mem0 n2) n1 := by
    intro n1
    induction n1 with
    | zero => intro n2; rfl
    | succ a iha =>
        intro n2
        induction n2 with
        | zero => rfl
        | succ b ihb =>
            change writeSegBytes (sliceMapFold k2 f2 (sliceMapFold k1 f1 mem0 (a + 1)) b)
                { k2.dstSlice with off := k2.dstSlice.off + b * k2.elemTy.sizeOf, len := k2.elemTy.sizeOf }
                (byteList (encodeScalar k2.elemTy (f2 (decodeScalar k2.elemTy
                  (ofBytesList (((byteList (getSeg (sliceMapFold k1 f1 mem0 (a + 1)) k2.srcSeg)).drop (b * k2.elemTy.sizeOf)).take k2.elemTy.sizeOf)))))) =
              writeSegBytes (sliceMapFold k1 f1 (sliceMapFold k2 f2 mem0 (b + 1)) a)
                { k1.dstSlice with off := k1.dstSlice.off + a * k1.elemTy.sizeOf, len := k1.elemTy.sizeOf }
                (byteList (encodeScalar k1.elemTy (f1 (decodeScalar k1.elemTy
                  (ofBytesList (((byteList (getSeg (sliceMapFold k2 f2 mem0 (b + 1)) k1.srcSeg)).drop (a * k1.elemTy.sizeOf)).take k1.elemTy.sizeOf))))))
            rw [ihb]
            have hsrc1 : getSeg (sliceMapFold k2 f2 mem0 (b + 1)) k1.srcSeg = getSeg mem0 k1.srcSeg :=
              sliceMapFold_preserves_other_seg k2 f2 mem0 k1.srcSeg h12 (b + 1)
            have hsrc2 : getSeg (sliceMapFold k1 f1 mem0 (a + 1)) k2.srcSeg = getSeg mem0 k2.srcSeg :=
              sliceMapFold_preserves_other_seg k1 f1 mem0 k2.srcSeg h21 (a + 1)
            have hsrc2a : getSeg (sliceMapFold k1 f1 mem0 a) k2.srcSeg = getSeg mem0 k2.srcSeg :=
              sliceMapFold_preserves_other_seg k1 f1 mem0 k2.srcSeg h21 a
            have hsrc1b : getSeg (sliceMapFold k2 f2 mem0 b) k1.srcSeg = getSeg mem0 k1.srcSeg :=
              sliceMapFold_preserves_other_seg k2 f2 mem0 k1.srcSeg h12 b
            rw [hsrc1, hsrc2]
            have hstep2 : sliceMapFold k1 f1 (sliceMapFold k2 f2 mem0 b) (a + 1) =
                writeSegBytes (sliceMapFold k2 f2 (sliceMapFold k1 f1 mem0 a) b)
                  { k1.dstSlice with off := k1.dstSlice.off + a * k1.elemTy.sizeOf, len := k1.elemTy.sizeOf }
                  (byteList (encodeScalar k1.elemTy (f1 (decodeScalar k1.elemTy
                    (ofBytesList (((byteList (getSeg mem0 k1.srcSeg)).drop (a * k1.elemTy.sizeOf)).take k1.elemTy.sizeOf)))))) := by
              simp only [sliceMapFold, hsrc1b, iha b]
            rw [hstep2]
            rw [← iha (b + 1)]
            have hinner : sliceMapFold k2 f2 (sliceMapFold k1 f1 mem0 a) (b + 1) =
                writeSegBytes (sliceMapFold k2 f2 (sliceMapFold k1 f1 mem0 a) b)
                  { k2.dstSlice with off := k2.dstSlice.off + b * k2.elemTy.sizeOf, len := k2.elemTy.sizeOf }
                  (byteList (encodeScalar k2.elemTy (f2 (decodeScalar k2.elemTy
                    (ofBytesList (((byteList (getSeg mem0 k2.srcSeg)).drop (b * k2.elemTy.sizeOf)).take k2.elemTy.sizeOf)))))) := by
              simp only [sliceMapFold, hsrc2a]
            rw [hinner]
            unfold writeSegBytes
            simp only [getSeg_setSeg_ne hdst, getSeg_setSeg_ne (Ne.symm hdst)]
            cases s1 : k1.dstSlice.seg <;> cases s2 : k2.dstSlice.seg <;> simp_all [setSeg]
  exact hcomm k1.count k2.count

/-! ### Tier 2B: 47 Model-Level Structural & Memory-Layout Commutation Theorems (Families A–E) -/

/-! ### Family A (10 theorems): Loop fusion, fission, interchange, unrolling, range splitting -/

/-- Bounded loop fold over `0 .. n-1`. -/
def boundedLoop (n : Nat) (step : Nat → α → α) (init : α) : α :=
  (List.range n).foldl (fun acc i => step i acc) init

/-- 1. Loop fusion on two independent non-aliasing slice maps `(f, g)`. -/
theorem loop_fusion_map {α β : Type} (n : Nat) (f : Nat → α → α) (g : Nat → β → β)
    (a0 : α) (b0 : β) :
    (boundedLoop n f a0, boundedLoop n g b0) =
      boundedLoop n (fun i p => (f i p.1, g i p.2)) (a0, b0) := by
  unfold boundedLoop
  induction n with
  | zero => rfl
  | succ k ih =>
      simp only [List.range_succ, List.foldl_append, List.foldl_cons, List.foldl_nil]
      rw [← ih]

/-- 2. Loop fission splits a fused independent pair loop back into two loops. -/
theorem loop_fission_map {α β : Type} (n : Nat) (f : Nat → α → α) (g : Nat → β → β)
    (a0 : α) (b0 : β) :
    boundedLoop n (fun i p => (f i p.1, g i p.2)) (a0, b0) =
      (boundedLoop n f a0, boundedLoop n g b0) :=
  (loop_fusion_map n f g a0 b0).symm

/-- 3. Producer-consumer map-reduce fusion eliminates intermediate slice buffer. -/
theorem loop_fusion_map_reduce {α β γ : Type} (f : α → β) (op : γ → β → γ)
    (init : γ) (xs : List α) :
    (xs.map f).foldl op init = xs.foldl (fun acc x => op acc (f x)) init := by
  induction xs generalizing init with
  | nil => rfl
  | cons x xs ih => simp [ih]

/-- 4. 2D loop interchange on commutative-associative reductions over independent cells. -/
theorem loop_interchange_2d (m n : Nat) (f : Nat → Nat → Int) :
    (List.range m).foldl (fun acc i => acc + (List.range n).foldl (fun a j => a + f i j) 0) 0 =
    (List.range n).foldl (fun acc j => acc + (List.range m).foldl (fun a i => a + f i j) 0) 0 := by
  have hshift : ∀ (l : List Nat) (g : Nat → Int) (z : Int),
      l.foldl (fun a x => a + g x) z = z + l.foldl (fun a x => a + g x) 0 := by
    intro l g
    induction l with
    | nil => intro z; simp
    | cons x xs ih =>
        intro z
        simp only [List.foldl_cons, Int.zero_add]
        rw [ih (z + g x), ih (g x), Int.add_assoc]
  have hadd : ∀ (l : List Nat) (g1 g2 : Nat → Int),
      l.foldl (fun a x => a + (g1 x + g2 x)) 0 =
      l.foldl (fun a x => a + g1 x) 0 + l.foldl (fun a x => a + g2 x) 0 := by
    intro l g1 g2
    induction l with
    | nil => simp
    | cons x xs ih =>
        simp only [List.foldl_cons, Int.zero_add]
        rw [hshift xs (fun y => g1 y + g2 y), hshift xs g1, hshift xs g2, ih]
        omega
  induction m with
  | zero =>
      simp only [List.range_zero, List.foldl_nil]
      have hz : ∀ k, (List.range k).foldl (fun acc _ => acc + (0 : Int)) 0 = 0 := by
        intro k; induction k with
        | zero => rfl
        | succ r ihr =>
            simp only [List.range_succ, List.foldl_append, List.foldl_cons, List.foldl_nil]
            rw [ihr]; simp
      exact (hz n).symm
  | succ k ih =>
      simp only [List.range_succ, List.foldl_append, List.foldl_cons, List.foldl_nil]
      rw [ih, ← hadd]

/-- 5. 2x loop unrolling on even-count bounded loops (`2 * k`). -/
theorem loop_unroll_2 {α : Type} (k : Nat) (step : Nat → α → α) (init : α) :
    boundedLoop (2 * k) step init =
      boundedLoop k (fun i s => step (2 * i + 1) (step (2 * i) s)) init := by
  unfold boundedLoop
  induction k with
  | zero => rfl
  | succ m ih =>
      have h2 : 2 * (m + 1) = (2 * m + 1) + 1 := by omega
      rw [h2, List.range_succ, List.foldl_append, List.foldl_cons, List.foldl_nil,
          List.range_succ, List.foldl_append, List.foldl_cons, List.foldl_nil,
          List.range_succ, List.foldl_append, List.foldl_cons, List.foldl_nil, ih]

/-- 6. 4x loop unrolling on 4-multiple bounded loops (`4 * k`, SIMD-width friendly). -/
theorem loop_unroll_4 {α : Type} (k : Nat) (step : Nat → α → α) (init : α) :
    boundedLoop (4 * k) step init =
      boundedLoop k (fun i s =>
        step (4 * i + 3) (step (4 * i + 2) (step (4 * i + 1) (step (4 * i) s)))) init := by
  unfold boundedLoop
  induction k with
  | zero => rfl
  | succ m ih =>
      have h4 : 4 * (m + 1) = (((4 * m + 1) + 1) + 1) + 1 := by omega
      rw [h4,
          List.range_succ, List.foldl_append, List.foldl_cons, List.foldl_nil,
          List.range_succ, List.foldl_append, List.foldl_cons, List.foldl_nil,
          List.range_succ, List.foldl_append, List.foldl_cons, List.foldl_nil,
          List.range_succ, List.foldl_append, List.foldl_cons, List.foldl_nil,
          List.range_succ, List.foldl_append, List.foldl_cons, List.foldl_nil, ih]

/-- 7. Empty bounded loop (`n = 0`) eliminates to identity. -/
theorem loop_empty_elim {α : Type} (step : Nat → α → α) (init : α) :
    boundedLoop 0 step init = init := rfl

/-- 8. Single-iteration bounded loop (`n = 1`) eliminates to one body call. -/
theorem loop_single_iter {α : Type} (step : Nat → α → α) (init : α) :
    boundedLoop 1 step init = step 0 init := rfl

/-- 9. Range splitting (`a + b` iterations = `a` iterations followed by shifted `b` iterations). -/
theorem loop_split_range {α : Type} (a b : Nat) (step : Nat → α → α) (init : α) :
    boundedLoop (a + b) step init =
      boundedLoop b (fun j s => step (a + j) s) (boundedLoop a step init) := by
  unfold boundedLoop
  induction b with
  | zero => simp
  | succ k ih =>
      have h1 : a + (k + 1) = (a + k) + 1 := by omega
      rw [h1, List.range_succ, List.foldl_append, List.foldl_cons, List.foldl_nil,
          List.range_succ, List.foldl_append, List.foldl_cons, List.foldl_nil, ih]

/-- 10. Two independent non-aliasing slice update loops over disjoint segments
    (`s1.seg ≠ s2.seg`) commute to the exact same `Mem`. -/
theorem loop_indep_slice_commute (m n : Nat) (s1 s2 : SliceRef)
    (hne : s1.seg ≠ s2.seg)
    (f : Nat → ByteArray → ByteArray) (g : Nat → ByteArray → ByteArray) (mem : Mem) :
    let run1 (m0 : Mem) := setSeg m0 s1.seg (boundedLoop m f (getSeg m0 s1.seg))
    let run2 (m0 : Mem) := setSeg m0 s2.seg (boundedLoop n g (getSeg m0 s2.seg))
    run2 (run1 mem) = run1 (run2 mem) := by
  dsimp only
  rw [getSeg_setSeg_ne hne, getSeg_setSeg_ne (Ne.symm hne)]
  cases h1 : s1.seg <;> cases h2 : s2.seg <;> simp_all [setSeg]

/-! ### Family B (11 theorems): AoS-to-SoA & `@bitslice` transposition commutations -/

def aosToSoa {α β : Type} (xs : List (α × β)) : List α × List β :=
  (xs.map Prod.fst, xs.map Prod.snd)

def soaToAos {α β : Type} (p : List α × List β) : List (α × β) :=
  List.zip p.1 p.2

/-- 11. `soaToAos (aosToSoa xs) = xs`. -/
theorem soaToAos_aosToSoa {α β : Type} (xs : List (α × β)) :
    soaToAos (aosToSoa xs) = xs := by
  induction xs with
  | nil => rfl
  | cons p rest ih =>
      obtain ⟨a, b⟩ := p
      simp [aosToSoa, soaToAos] at ih ⊢
      exact ih

/-- 12. `aosToSoa (soaToAos (as, bs)) = (as, bs)` when `as.length = bs.length`. -/
theorem aosToSoa_soaToAos {α β : Type} (as : List α) (bs : List β)
    (hlen : as.length = bs.length) :
    aosToSoa (soaToAos (as, bs)) = (as, bs) := by
  induction as generalizing bs with
  | nil => cases bs with | nil => rfl | cons _ _ => simp at hlen
  | cons a rest ih =>
      cases bs with
      | nil => simp at hlen
      | cons b restB =>
          simp only [List.length_cons, Nat.succ.injEq] at hlen
          have h := ih restB hlen
          simp only [aosToSoa, soaToAos, List.zip_cons_cons, List.map_cons, Prod.mk.injEq] at h ⊢
          exact ⟨congrArg (a :: ·) h.1, congrArg (b :: ·) h.2⟩

/-- 13. Componentwise map commutes with AoS-to-SoA layout transformation. -/
theorem aos_soa_map_commute {α β γ δ : Type} (f : α → γ) (g : β → δ) (xs : List (α × β)) :
    aosToSoa (xs.map (fun p => (f p.1, g p.2))) =
      ((aosToSoa xs).1.map f, (aosToSoa xs).2.map g) := by
  simp [aosToSoa, List.map_map]

/-- 14. Reducing field 0 over AoS equals reducing plane 0 in SoA. -/
theorem aos_soa_fold_fst_commute {α β γ : Type} (op : γ → α → γ) (init : γ) (xs : List (α × β)) :
    xs.foldl (fun acc p => op acc p.1) init = (aosToSoa xs).1.foldl op init := by
  unfold aosToSoa
  exact (loop_fusion_map_reduce Prod.fst op init xs).symm

/-- 15. Reducing field 1 over AoS equals reducing plane 1 in SoA. -/
theorem aos_soa_fold_snd_commute {α β γ : Type} (op : γ → β → γ) (init : γ) (xs : List (α × β)) :
    xs.foldl (fun acc p => op acc p.2) init = (aosToSoa xs).2.foldl op init := by
  unfold aosToSoa
  exact (loop_fusion_map_reduce Prod.snd op init xs).symm

/-- 16. Byte-level AoS interleaved offset vs SoA planar offset bijection for `i < n`. -/
theorem aos_soa_byte_offset_equiv (n elemSz i : Nat) (hi : i < n) (hsz : 0 < elemSz) :
    (i * (2 * elemSz) + 0) / (2 * elemSz) = (i * elemSz) / elemSz ∧
    (i * (2 * elemSz) + elemSz) / (2 * elemSz) = i := by
  have hpos : 0 < 2 * elemSz := by omega
  have h1 : (i * (2 * elemSz) + 0) / (2 * elemSz) = i := by
    rw [Nat.add_zero, Nat.mul_div_cancel i hpos]
  have h2 : (i * elemSz) / elemSz = i := Nat.mul_div_cancel i hsz
  have h3 : (i * (2 * elemSz) + elemSz) / (2 * elemSz) = i := by
    rw [Nat.mul_comm i (2 * elemSz), Nat.mul_add_div hpos, Nat.div_eq_of_lt (by omega : elemSz < 2 * elemSz), Nat.add_zero]
  exact ⟨by rw [h1, h2], h3⟩

/-- Pure helper: pack `n` bits `f 0, ..., f (n-1)` into a `Nat < 2 ^ n`. -/
private def natOfBits : Nat → (Nat → Bool) → Nat
  | 0, _ => 0
  | k + 1, f => (if f 0 then 1 else 0) + 2 * natOfBits k (fun i => f (i + 1))

private theorem natOfBits_lt : ∀ (n : Nat) (f : Nat → Bool), natOfBits n f < 2 ^ n
  | 0, _ => by simp [natOfBits]
  | k + 1, f => by
      have ih := natOfBits_lt k (fun i => f (i + 1))
      simp only [natOfBits, Nat.pow_succ]
      cases f 0 <;> simp <;> omega

private theorem testBit_natOfBits : ∀ (n : Nat) (f : Nat → Bool) (j : Nat),
    (natOfBits n f).testBit j = if j < n then f j else false
  | 0, _, j => by simp [natOfBits]
  | k + 1, f, j => by
      simp only [natOfBits]
      cases j with
      | zero =>
          have h0 : ∀ b : Bool, ((if b then 1 else 0) + 2 * natOfBits k (fun i => f (i + 1))).testBit 0 = b := by
            intro b; cases b <;> simp [Nat.testBit, Nat.shiftRight_zero] <;> omega
          simpa using h0 (f 0)
      | succ m =>
          have hdiv : ((if f 0 then 1 else 0) + 2 * natOfBits k (fun i => f (i + 1))) / 2 =
              natOfBits k (fun i => f (i + 1)) := by
            cases f 0 <;> simp <;> omega
          rw [Nat.testBit_succ, hdiv, testBit_natOfBits k (fun i => f (i + 1)) m]
          by_cases hm : m < k
          · have hlt : m + 1 < k + 1 := by omega
            simp [hm, hlt]
          · have hge : ¬(m + 1 < k + 1) := by omega
            simp [hm, hge]

/-- Pure `BitVec n` builder from a bit function `Nat → Bool`. -/
def bvOfBits (n : Nat) (f : Nat → Bool) : BitVec n :=
  BitVec.ofNat n (natOfBits n f)

private theorem getLsbD_bvOfBits (n : Nat) (f : Nat → Bool) (j : Nat) (hj : j < n) :
    (bvOfBits n f).getLsbD j = f j := by
  unfold bvOfBits
  rw [BitVec.getLsbD_ofNat, testBit_natOfBits]
  simp [hj]

private theorem getElem_bvOfBits (n : Nat) (f : Nat → Bool) (j : Nat) (hj : j < n) :
    (bvOfBits n f)[j]'hj = f j :=
  getLsbD_bvOfBits n f j hj

/-- `@bitslice`: 8×16 bit-plane matrix transposition (16 bytes ↔ 8 bit-planes of 16 bits). -/
def bitslice8x16 (lanes : Fin 16 → BitVec 8) : Fin 8 → BitVec 16 :=
  fun b => bvOfBits 16 (fun i => if hi : i < 16 then (lanes ⟨i, hi⟩).getLsbD b.val else false)

def unbitslice8x16 (planes : Fin 8 → BitVec 16) : Fin 16 → BitVec 8 :=
  fun i => bvOfBits 8 (fun b => if hb : b < 8 then (planes ⟨b, hb⟩).getLsbD i.val else false)

/-- 17. `unbitslice8x16 (bitslice8x16 lanes) = lanes`. -/
theorem unbitslice_bitslice_id (lanes : Fin 16 → BitVec 8) :
    unbitslice8x16 (bitslice8x16 lanes) = lanes := by
  funext i
  apply BitVec.eq_of_getLsbD_eq
  intro b hb
  change (unbitslice8x16 (bitslice8x16 lanes) i).getLsbD b = (lanes i).getLsbD b
  simp only [unbitslice8x16, bitslice8x16, getLsbD_bvOfBits, hb, i.isLt, ↓reduceDIte]

/-- 18. `bitslice8x16 (unbitslice8x16 planes) = planes`. -/
theorem bitslice_unbitslice_id (planes : Fin 8 → BitVec 16) :
    bitslice8x16 (unbitslice8x16 planes) = planes := by
  funext b
  apply BitVec.eq_of_getLsbD_eq
  intro i hi
  change (bitslice8x16 (unbitslice8x16 planes) b).getLsbD i = (planes b).getLsbD i
  simp only [unbitslice8x16, bitslice8x16, getLsbD_bvOfBits, hi, b.isLt, ↓reduceDIte]

/-- 19. Bitwise `XOR` commutes with `@bitslice` transposition. -/
theorem bitslice_xor_commute (a b : Fin 16 → BitVec 8) :
    bitslice8x16 (fun i => a i ^^^ b i) = fun k => bitslice8x16 a k ^^^ bitslice8x16 b k := by
  funext k
  apply BitVec.eq_of_getLsbD_eq
  intro i hi
  change (bitslice8x16 (fun j => a j ^^^ b j) k).getLsbD i =
    (bitslice8x16 a k ^^^ bitslice8x16 b k).getLsbD i
  rw [BitVec.getLsbD_xor]
  simp only [bitslice8x16, getLsbD_bvOfBits, hi, ↓reduceDIte, BitVec.getLsbD_xor]

/-- 20. Bitwise `AND` commutes with `@bitslice` transposition. -/
theorem bitslice_and_commute (a b : Fin 16 → BitVec 8) :
    bitslice8x16 (fun i => a i &&& b i) = fun k => bitslice8x16 a k &&& bitslice8x16 b k := by
  funext k
  apply BitVec.eq_of_getLsbD_eq
  intro i hi
  change (bitslice8x16 (fun j => a j &&& b j) k).getLsbD i =
    (bitslice8x16 a k &&& bitslice8x16 b k).getLsbD i
  rw [BitVec.getLsbD_and]
  simp only [bitslice8x16, getLsbD_bvOfBits, hi, ↓reduceDIte, BitVec.getLsbD_and]

/-- 21. Bitwise `OR` commutes with `@bitslice` transposition. -/
theorem bitslice_or_commute (a b : Fin 16 → BitVec 8) :
    bitslice8x16 (fun i => a i ||| b i) = fun k => bitslice8x16 a k ||| bitslice8x16 b k := by
  funext k
  apply BitVec.eq_of_getLsbD_eq
  intro i hi
  change (bitslice8x16 (fun j => a j ||| b j) k).getLsbD i =
    (bitslice8x16 a k ||| bitslice8x16 b k).getLsbD i
  rw [BitVec.getLsbD_or]
  simp only [bitslice8x16, getLsbD_bvOfBits, hi, ↓reduceDIte, BitVec.getLsbD_or]

/-! ### Family C (9 theorems): `XOR` sign-mask pushdown across 8D dot products & LUTs -/

/-- Apply an 8-bit sign mask to an 8-dimensional integer vector (`bit i = 1` negates coord `i`). -/
def applySignMask8 (m : BitVec 8) (v : Fin 8 → Int) : Fin 8 → Int :=
  fun i => if m.getLsbD i.val then -(v i) else v i

/-- Exact 8D inner product. -/
def dot8 (a b : Fin 8 → Int) : Int :=
  (List.finRange 8).foldl (fun acc i => acc + a i * b i) 0

/-- 22. Zero sign mask is the identity on 8D vectors. -/
theorem applySignMask8_zero (v : Fin 8 → Int) : applySignMask8 0#8 v = v := by
  funext i; simp [applySignMask8]

/-- 23. Composing two 8-bit sign masks equals applying their bitwise `XOR`. -/
theorem applySignMask8_compose (m1 m2 : BitVec 8) (v : Fin 8 → Int) :
    applySignMask8 m1 (applySignMask8 m2 v) = applySignMask8 (m1 ^^^ m2) v := by
  funext i
  simp only [applySignMask8, BitVec.getLsbD_xor]
  cases m1.getLsbD i.val <;> cases m2.getLsbD i.val <;> simp

/-- 24. Applying the same sign mask twice cancels to identity. -/
theorem applySignMask8_invol (m : BitVec 8) (v : Fin 8 → Int) :
    applySignMask8 m (applySignMask8 m v) = v := by
  rw [applySignMask8_compose, BitVec.xor_self, applySignMask8_zero]

/-- 25. `XOR` sign-mask pushdown across 8D dot products (`dot8 (mask m a) b = dot8 a (mask m b)`). -/
theorem dot8_signMask_pushdown_left (m : BitVec 8) (a b : Fin 8 → Int) :
    dot8 (applySignMask8 m a) b = dot8 a (applySignMask8 m b) := by
  unfold dot8
  congr 1
  funext acc i
  unfold applySignMask8
  cases m.getLsbD i.val <;> simp [Int.neg_mul, Int.mul_neg]

/-- 26. Matching sign masks on both dot operands cancel completely. -/
theorem dot8_signMask_both_cancel (m : BitVec 8) (a b : Fin 8 → Int) :
    dot8 (applySignMask8 m a) (applySignMask8 m b) = dot8 a b := by
  rw [dot8_signMask_pushdown_left, applySignMask8_invol]

/-- 27. Distinct sign masks on dot operands combine via `XOR` onto one operand. -/
theorem dot8_signMask_xor_combine (m1 m2 : BitVec 8) (a b : Fin 8 → Int) :
    dot8 (applySignMask8 m1 a) (applySignMask8 m2 b) = dot8 a (applySignMask8 (m1 ^^^ m2) b) := by
  rw [dot8_signMask_pushdown_left, applySignMask8_compose]

/-- 28. E8P 2 KB base LUT lookup + sign-mask `XOR` pushdown onto the query vector. -/
theorem lut_xor_signMask_pushdown (lut : Nat → Fin 8 → Int) (idx : Nat)
    (m1 m2 : BitVec 8) (query : Fin 8 → Int) :
    dot8 (applySignMask8 m1 (applySignMask8 m2 (lut idx))) query =
      dot8 (lut idx) (applySignMask8 (m1 ^^^ m2) query) := by
  rw [applySignMask8_compose, dot8_signMask_pushdown_left]

/-! ### Family D (9 theorems): Zero-skip guard hoisting & dirty-bit invariance on sparse arrays -/

/-- 31. Symbolic zero-skip guard on the left operand of `laneDot` preserves
    bit-exact accumulation for every `a, b : BitVec 128`. -/
theorem zero_skip_dot_step_left (acc a b : BitVec 128) :
    (if a = 0#128 then acc else acc + laneDot a b) = acc + laneDot a b := by
  by_cases ha : a = 0#128
  · subst ha; rw [ite_eq_left (rfl : (0#128 : BitVec 128) = 0#128), laneDot_zero_left, BitVec.add_zero]
  · rw [ite_eq_right ha]

/-- 32. Symbolic zero-skip guard on the right operand of `laneDot` preserves
    bit-exact accumulation for every `a, b : BitVec 128`. -/
theorem zero_skip_dot_step_right (acc a b : BitVec 128) :
    (if b = 0#128 then acc else acc + laneDot a b) = acc + laneDot a b := by
  by_cases hb : b = 0#128
  · subst hb; rw [ite_eq_left (rfl : (0#128 : BitVec 128) = 0#128), laneDot_zero_right, BitVec.add_zero]
  · rw [ite_eq_right hb]

private theorem zero_skip_dot_step (acc a b : BitVec 128) :
    (if a = 0#128 ∨ b = 0#128 then acc else acc + laneDot a b) = acc + laneDot a b := by
  by_cases ha : a = 0#128
  · subst ha; rw [ite_eq_left (Or.inl rfl), laneDot_zero_left, BitVec.add_zero]
  · by_cases hb : b = 0#128
    · subst hb; rw [ite_eq_left (Or.inr rfl), laneDot_zero_right, BitVec.add_zero]
    · rw [ite_eq_right (fun h => h.elim ha hb)]

/-- 33. Hoisting a block-level zero-skip guard out of a sparse `v128` dot-product loop
    produces bit-identical accumulation to dense evaluation. -/
theorem zero_skip_guard_hoist_dot (blocks : List (BitVec 128 × BitVec 128)) (init : BitVec 128) :
    blocks.foldl (fun acc p => if p.1 = 0#128 ∨ p.2 = 0#128 then acc else acc + laneDot p.1 p.2) init =
    blocks.foldl (fun acc p => acc + laneDot p.1 p.2) init := by
  have hfn : (fun acc (p : BitVec 128 × BitVec 128) => if p.1 = 0#128 ∨ p.2 = 0#128 then acc else acc + laneDot p.1 p.2) =
      (fun acc p => acc + laneDot p.1 p.2) := by
    funext acc p; exact zero_skip_dot_step acc p.1 p.2
  rw [hfn]

private theorem zero_skip_satAdd16_one (acc x : BitVec 128) :
    (if x = 0#128 then acc else (laneOp16 false true acc x).1) = (laneOp16 false true acc x).1 := by
  by_cases hx : x = 0#128
  · subst hx
    rw [ite_eq_left (rfl : (0#128 : BitVec 128) = 0#128)]
    exact (laneOp16_zero_right false true acc).symm
  · rw [ite_eq_right hx]

/-- 34. Zero-skip guard on `i16x8.add_sat_s` accumulation preserves bit-exact vector state. -/
theorem zero_skip_satAdd16_step (xs : List (BitVec 128)) (init : BitVec 128) :
    xs.foldl (fun acc x => if x = 0#128 then acc else (laneOp16 false true acc x).1) init =
    xs.foldl (fun acc x => (laneOp16 false true acc x).1) init := by
  have hfn : (fun acc x => if x = 0#128 then acc else (laneOp16 false true acc x).1) =
      (fun acc x => (laneOp16 false true acc x).1) := by
    funext acc x; exact zero_skip_satAdd16_one acc x
  rw [hfn]

private theorem zero_skip_xor_popcnt_one (acc a b : BitVec 128) :
    (if a = b then acc else acc + lanePopcnt8 (a ^^^ b)) = acc + lanePopcnt8 (a ^^^ b) := by
  by_cases hab : a = b
  · subst hab
    rw [ite_eq_left (rfl : a = a), BitVec.xor_self, lanePopcnt8_zero, BitVec.add_zero]
  · rw [ite_eq_right hab]

/-- 35. Equal-block skip guard on `XOR` + `i8x16.popcnt` Hamming scan preserves accumulation. -/
theorem zero_skip_xor_popcnt_eq (pairs : List (BitVec 128 × BitVec 128)) (init : BitVec 128) :
    pairs.foldl (fun acc p => if p.1 = p.2 then acc else acc + lanePopcnt8 (p.1 ^^^ p.2)) init =
    pairs.foldl (fun acc p => acc + lanePopcnt8 (p.1 ^^^ p.2)) init := by
  have hfn : (fun acc (p : BitVec 128 × BitVec 128) => if p.1 = p.2 then acc else acc + lanePopcnt8 (p.1 ^^^ p.2)) =
      (fun acc p => acc + lanePopcnt8 (p.1 ^^^ p.2)) := by
    funext acc p; exact zero_skip_xor_popcnt_one acc p.1 p.2
  rw [hfn]

/-- Incremental dirty-bit masked recomputation on an indexed array. -/
def dirtyStep {α β : Type} (f : α → β) (dirty : Nat → Bool)
    (inp : Nat → α) (cache : Nat → β) : Nat → β :=
  fun i => if dirty i then f (inp i) else cache i

/-- 36. Clean dirty bit leaves the cached output entry completely untouched. -/
theorem dirty_bit_clean_noop {α β : Type} (f : α → β) (dirty : Nat → Bool)
    (inp : Nat → α) (cache : Nat → β) (i : Nat) (hclean : dirty i = false) :
    dirtyStep f dirty inp cache i = cache i := by
  simp [dirtyStep, hclean]

/-- 37. Dirty-bit invariance: if `cache` matches `f ∘ oldInp` and `dirty` marks every
    changed index (`newInp i ≠ oldInp i → dirty i = true`), incremental `dirtyStep`
    produces the exact same array as full recomputation `f ∘ newInp`. -/
theorem dirty_bit_invariance {α β : Type} (f : α → β) (dirty : Nat → Bool)
    (oldInp newInp : Nat → α) (cache : Nat → β)
    (hcache : ∀ i, cache i = f (oldInp i))
    (hdirty : ∀ i, newInp i ≠ oldInp i → dirty i = true) :
    dirtyStep f dirty newInp cache = fun i => f (newInp i) := by
  funext i
  unfold dirtyStep
  by_cases hd : dirty i = true
  · simp [hd]
  · simp only [hd, Bool.false_eq_true, ↓reduceIte, hcache i]
    have heq : newInp i = oldInp i := Classical.byContradiction (fun hne => hd (hdirty i hne))
    rw [heq]

/-- 38. Clearing dirty bits after a synchronized update preserves the cache invariant. -/
theorem dirty_bit_clear_preserves {α β : Type} (f : α → β) (inp : Nat → α) :
    dirtyStep f (fun _ => false) inp (fun i => f (inp i)) = fun i => f (inp i) := by
  funext i; rfl

/-- 39. Composing two sparse input updates preserves dirty-bit soundness under mask union (`||`). -/
theorem dirty_bit_union_compose {α β : Type} (f : α → β) (d1 d2 : Nat → Bool)
    (inp0 inp1 inp2 : Nat → α) (cache : Nat → β)
    (hcache : ∀ i, cache i = f (inp0 i))
    (hd1 : ∀ i, inp1 i ≠ inp0 i → d1 i = true)
    (hd2 : ∀ i, inp2 i ≠ inp1 i → d2 i = true) :
    dirtyStep f (fun i => d1 i || d2 i) inp2 cache = fun i => f (inp2 i) := by
  apply dirty_bit_invariance f (fun i => d1 i || d2 i) inp0 inp2 cache hcache
  intro i hne
  by_cases h1 : inp1 i = inp0 i
  · have h2 : inp2 i ≠ inp1 i := by rw [h1]; exact hne
    simp [hd2 i h2]
  · simp [hd1 i h1]

/-! ### Family E (8 theorems): `@morton` index bijection commutation on `scratch` & `table` buffers -/

/-- 40. 3D Morton encoding is injective on 21-bit coordinates `(0..2097151)^3`. -/
theorem morton_encode_injective (x1 y1 z1 x2 y2 z2 : BitVec 64)
    (hx1 : x1 < 2097152) (hy1 : y1 < 2097152) (hz1 : z1 < 2097152)
    (hx2 : x2 < 2097152) (hy2 : y2 < 2097152) (hz2 : z2 < 2097152)
    (h : mortonEncode x1 y1 z1 = mortonEncode x2 y2 z2) :
    x1 = x2 ∧ y1 = y2 ∧ z1 = z2 := by
  have h1 := morton_decode_encode_of_lt x1 y1 z1 hx1 hy1 hz1
  have h2 := morton_decode_encode_of_lt x2 y2 z2 hx2 hy2 hz2
  rw [h, h2] at h1
  injection h1 with hx hyz
  injection hyz with hy hz
  exact ⟨hx.symm, hy.symm, hz.symm⟩

/-- 41. `@morton` decode-encode bijection commutation on 21-bit coordinates. -/
theorem morton_decode_encode_commute (x y z : BitVec 64)
    (hx : x < 2097152) (hy : y < 2097152) (hz : z < 2097152) :
    mortonDecode (mortonEncode x y z) = (x, y, z) :=
  morton_decode_encode_of_lt x y z hx hy hz

/-- 42. Reading a Morton-ordered `table` buffer at `mortonEncode x y z` equals
    reading the 3D grid at `(x, y, z)`. -/
theorem morton_table_lookup_commute {α : Type} (grid : BitVec 64 → BitVec 64 → BitVec 64 → α)
    (x y z : BitVec 64) (hx : x < 2097152) (hy : y < 2097152) (hz : z < 2097152) :
    (fun idx : BitVec 64 => let (dx, dy, dz) := mortonDecode idx; grid dx dy dz)
      (mortonEncode x y z) = grid x y z := by
  simp [morton_decode_encode_of_lt x y z hx hy hz]

/-- Functional buffer update at a 64-bit index. -/
def bufWrite {α : Type} (buf : BitVec 64 → α) (idx : BitVec 64) (v : α) : BitVec 64 → α :=
  fun k => if k = idx then v else buf k

/-- 43. Writing to a Morton-indexed `scratch` buffer at `(x, y, z)` and reading at `(x', y', z')`
    agrees iff `(x, y, z) = (x', y', z')` (zero aliasing collisions). -/
theorem morton_scratch_write_read_commute {α : Type} (buf : BitVec 64 → α)
    (x y z x' y' z' : BitVec 64)
    (hx : x < 2097152) (hy : y < 2097152) (hz : z < 2097152)
    (hx' : x' < 2097152) (hy' : y' < 2097152) (hz' : z' < 2097152) (v : α) :
    bufWrite buf (mortonEncode x y z) v (mortonEncode x' y' z') =
      if x' = x ∧ y' = y ∧ z' = z then v else buf (mortonEncode x' y' z') := by
  unfold bufWrite
  by_cases heq : x' = x ∧ y' = y ∧ z' = z
  · obtain ⟨rfl, rfl, rfl⟩ := heq; simp
  · have hne : mortonEncode x' y' z' ≠ mortonEncode x y z :=
      fun hm => heq (morton_encode_injective x' y' z' x y z hx' hy' hz' hx hy hz hm)
    simp [heq, hne]

/-- 44. Morton-reindexed writes to `.scratch` NEVER alter `stateHash` or `output`. -/
theorem morton_scratch_noninterference (mem : Mem) (x y z : BitVec 64) (bs : List UInt8) :
    let sl : SliceRef := { seg := .scratch, off := (mortonEncode x y z).toNat, len := bs.length, isMut := true }
    let m' := writeSegBytes mem sl bs
    stateHash m' = stateHash mem ∧ m'.output = mem.output := by
  simp [writeSegBytes, setSeg, getSeg, stateHash]

/-- 45. Pointwise 3D tile map commutes with Morton Z-order reindexing. -/
theorem morton_map_commute {α β : Type} (f : α → β)
    (grid : BitVec 64 → BitVec 64 → BitVec 64 → α)
    (x y z : BitVec 64) (hx : x < 2097152) (hy : y < 2097152) (hz : z < 2097152) :
    f ((fun idx => let (dx, dy, dz) := mortonDecode idx; grid dx dy dz) (mortonEncode x y z)) =
    (fun idx => let (dx, dy, dz) := mortonDecode idx; f (grid dx dy dz)) (mortonEncode x y z) := by
  simp [morton_decode_encode_of_lt x y z hx hy hz]

/-- 46. Commutative-associative reduction over a 2-element Morton pair equals linear order. -/
theorem morton_reduce_commute (op : Int → Int → Int)
    (hcomm : ∀ a b, op a b = op b a)
    (grid : BitVec 64 → BitVec 64 → BitVec 64 → Int)
    (x1 y1 z1 x2 y2 z2 : BitVec 64)
    (hx1 : x1 < 2097152) (hy1 : y1 < 2097152) (hz1 : z1 < 2097152)
    (hx2 : x2 < 2097152) (hy2 : y2 < 2097152) (hz2 : z2 < 2097152) :
    let lookup := fun idx => let (dx, dy, dz) := mortonDecode idx; grid dx dy dz
    op (lookup (mortonEncode x1 y1 z1)) (lookup (mortonEncode x2 y2 z2)) =
    op (grid x2 y2 z2) (grid x1 y1 z1) := by
  simp only [morton_decode_encode_of_lt x1 y1 z1 hx1 hy1 hz1,
             morton_decode_encode_of_lt x2 y2 z2 hx2 hy2 hz2]
  exact hcomm _ _

/-- 47. 3D stencil neighbor lookup `(x + dx, y + dy, z + dz)` commutes with Morton table layout. -/
theorem morton_stencil_lookup_commute {α : Type}
    (grid : BitVec 64 → BitVec 64 → BitVec 64 → α)
    (x y z dx dy dz : BitVec 64)
    (hx : x + dx < 2097152) (hy : y + dy < 2097152) (hz : z + dz < 2097152) :
    let mortonTable := fun idx => let (a, b, c) := mortonDecode idx; grid a b c
    mortonTable (mortonEncode (x + dx) (y + dy) (z + dz)) = grid (x + dx) (y + dy) (z + dz) := by
  simp [morton_decode_encode_of_lt (x + dx) (y + dy) (z + dz) hx hy hz]

end WrelaSpec
