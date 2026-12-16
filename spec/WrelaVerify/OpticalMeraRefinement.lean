/- Phase 42 §5.3–5.5 OpticalMera / WTT2 Fail-Closed Refinement (`VERIFICATION_BACKLOG.md:77`):
   Built directly on `WrelaIR.OpticalMeraCert`, `WrelaVerify.History`, and
   `WrelaVerify.Discrimination`.

   Refines `cartridges/std/optical_tt.Wrela` and `cartridges/std/observe_holo.Wrela`
   bit-for-bit:
   1. Exact `byte_at` signed `i8` range (`[-128, 127]`), `rounded` antisymmetry &
      shift-range bounds (`q ∈ [-2, 12]`), and signed-32-bit overflow safety across
      all 6 `OpticalTT` cores (`8 * 128 * 1048575 < 2^31`) + `finalize_channel` /
      `defect_delta` / `mera_finalize8`.
   2. Exact `wtt2_header_ok` characterization (`'WTT2' = 844387415`, `rank = 8`,
      `bins = 32`, all 6 shifts `∈ [-2, 12]`) and 3-scale `mera_select_level`
      distance partition completeness (`L0 > 15m`, `L1 2..15m`, `L2 ≤ 2m`).
   3. `couple_delta_flux_rgb` signed-32-bit overflow safety & exact 24-bit RGB
      channel extraction, plus **fail-closed fallback equivalence**: invalid magic,
      rank, bins, out-of-range shift (`q0 = 13` / `-3`), occluder violation, OR
      uncertified sentinel (`lane7 = 255`) ALL produce bit-identical `exactRgb`,
      refining `WrelaIR.OpticalMeraCert.evalHoloCell` and `History.Sufficient`.
   4. Concrete inhabited positive witness + sharp negative controls (`q0 = 13`,
      `w0 = 0`, `lane7 = 255`, and uncharged fallback work budget violation).

   ZERO forbidden TCB tokens; strictly within `{propext, Quot.sound, Classical.choice}`. -/
import WrelaIR.OpticalMeraCert
import WrelaVerify.History
import WrelaVerify.Discrimination

namespace WrelaVerify.OpticalMeraRefinement
open WrelaCore WrelaLang WrelaIR WrelaIR.OpticalMeraCert WrelaVerify.History WrelaVerify.History.Discrimination

/-! ### Part 1: Exact `OpticalTT` Fixed-Point Arithmetic & 6-Core `i32` Overflow Safety -/

/-- Exact integer clamp matching Wrela `clamp(x, lo, hi)`. -/
def clampI (x lo hi : Int) : Int :=
  if x < lo then lo else if x > hi then hi else x

private theorem clampI_bounds (x lo hi : Int) (h : lo ≤ hi) :
    lo ≤ clampI x lo hi ∧ clampI x lo hi ≤ hi := by
  unfold clampI
  split <;> try split
  all_goals omega

/-- Canonical WTT2 magic word `'WTT2'` = `0x32545457` = `844387415`. -/
def WTT2_MAGIC : Int := 844387415

/-- Exact `std/optical_tt.Wrela:6-9` signed-byte extraction from a 32-bit word. -/
def byteAt (word : Int) (offset : Nat) : Int :=
  let u := (word / ((2 ^ (offset * 8) : Nat) : Int)) % 256
  if u ≥ 128 then u - 256 else u

/-- Exact signed `i8` range theorem for `OpticalTT__byte_at`. -/
theorem byteAt_i8_range (word : Int) (offset : Nat) :
    -128 ≤ byteAt word offset ∧ byteAt word offset ≤ 127 := by
  unfold byteAt
  dsimp only
  have hmod0 : 0 ≤ (word / ((2 ^ (offset * 8) : Nat) : Int)) % 256 :=
    Int.emod_nonneg _ (by omega)
  have hmod1 : (word / ((2 ^ (offset * 8) : Nat) : Int)) % 256 < 256 :=
    Int.emod_lt_of_pos _ (by omega)
  split <;> omega

/-- Exact `std/optical_tt.Wrela:10-15` round-nearest-ties-away-from-zero power-of-two shift. -/
def rounded (total q : Int) : Int :=
  let bits : Nat := (clampI q 1 20).toNat
  let mag : Int := (total.natAbs : Int)
  let r : Int := (mag + ((2 ^ (bits - 1) : Nat) : Int)) / ((2 ^ bits : Nat) : Int)
  let lshift : Nat := (clampI (-q) 0 8).toNat
  let amount : Int := if q > 0 then r else mag * ((2 ^ lshift : Nat) : Int)
  if total < 0 then -amount else amount

private theorem rounded_zero (q : Int) : rounded 0 q = 0 := by
  unfold rounded
  dsimp only
  have h0 : ((0 : Int).natAbs : Int) = 0 := rfl
  rw [h0, ite_eq_right (by omega : ¬ ((0 : Int) < 0))]
  by_cases hqp : q > 0
  · rw [ite_eq_left hqp, Int.zero_add]
    have hbits : 1 ≤ (clampI q 1 20).toNat := by
      obtain ⟨hlo, _⟩ := clampI_bounds q 1 20 (by omega)
      omega
    have hlt : 2 ^ ((clampI q 1 20).toNat - 1) < 2 ^ (clampI q 1 20).toNat :=
      Nat.pow_lt_pow_right (by omega) (by omega)
    exact Int.ediv_eq_zero_of_lt (Int.natCast_nonneg _) (Int.ofNat_lt.mpr hlt)
  · rw [ite_eq_right hqp, Int.zero_mul]

/-- Exact odd symmetry & zero preservation of `OpticalTT__rounded`. -/
theorem rounded_antisymmetric (total q : Int) :
    rounded (-total) q = -rounded total q ∧ rounded 0 q = 0 := by
  refine ⟨?_, rounded_zero q⟩
  by_cases hz : total = 0
  · subst hz
    rw [Int.neg_zero, rounded_zero q, Int.neg_zero]
  · unfold rounded
    simp only [Int.natAbs_neg]
    by_cases hlt : total < 0
    · have hgt : ¬ (-total < 0) := by omega
      rw [ite_eq_right hgt, ite_eq_left hlt, Int.neg_neg]
    · have hneg : -total < 0 := by omega
      rw [ite_eq_left hneg, ite_eq_right hlt]

/-- Exact shift-range bound for `OpticalTT__rounded` across `q ∈ [-2, 12]`:
    - For `1 ≤ q ≤ 12`: `|rounded total q| ≤ |total|` and `|2^q * rounded total q - total| ≤ 2^(q-1)`.
    - For `-2 ≤ q ≤ 0`: `|rounded total q| ≤ 4 * |total|`. -/
theorem rounded_shift_bound (total q : Int) (hqlo : -2 ≤ q) (hqhi : q ≤ 12) :
    (q > 0 →
      (rounded total q).natAbs ≤ total.natAbs ∧
      (((2 ^ q.toNat : Nat) : Int) * rounded total q - total).natAbs ≤ 2 ^ (q.toNat - 1)) ∧
    (q ≤ 0 → (rounded total q).natAbs ≤ 4 * total.natAbs) := by
  constructor
  · intro hqp
    have hclamp : clampI q 1 20 = q := by
      unfold clampI
      rw [ite_eq_right (by omega), ite_eq_right (by omega)]
    have hq1 : 1 ≤ q.toNat := by omega
    have hpow2 : 2 ^ q.toNat = 2 * 2 ^ (q.toNat - 1) := by
      have hsucc : 2 ^ ((q.toNat - 1) + 1) = 2 * 2 ^ (q.toNat - 1) := by
        rw [Nat.pow_succ, Nat.mul_comm]
      have heq : q.toNat = (q.toNat - 1) + 1 := by omega
      rw [← hsucc, ← heq]
    have hhalfPos : 0 < 2 ^ (q.toNat - 1) := Nat.two_pow_pos (q.toNat - 1)
    have hdenPosN : 0 < 2 ^ q.toNat := Nat.two_pow_pos q.toNat
    have hdenPos : (0 : Int) < ((2 ^ q.toNat : Nat) : Int) := Int.ofNat_lt.mpr hdenPosN
    let r : Int := ((total.natAbs : Int) + ((2 ^ (q.toNat - 1) : Nat) : Int)) / ((2 ^ q.toNat : Nat) : Int)
    have hrNonneg : 0 ≤ r := Int.ediv_nonneg (by omega) (by omega)
    have hrMod : ((total.natAbs : Int) + ((2 ^ (q.toNat - 1) : Nat) : Int)) % ((2 ^ q.toNat : Nat) : Int) +
        ((2 ^ q.toNat : Nat) : Int) * r =
        (total.natAbs : Int) + ((2 ^ (q.toNat - 1) : Nat) : Int) :=
      Int.emod_add_mul_ediv _ _
    have hrem0 : 0 ≤ ((total.natAbs : Int) + ((2 ^ (q.toNat - 1) : Nat) : Int)) % ((2 ^ q.toNat : Nat) : Int) :=
      Int.emod_nonneg _ (by omega)
    have hremLt : ((total.natAbs : Int) + ((2 ^ (q.toNat - 1) : Nat) : Int)) % ((2 ^ q.toNat : Nat) : Int) <
        ((2 ^ q.toNat : Nat) : Int) :=
      Int.emod_lt_of_pos _ hdenPos
    have hrLe : r ≤ (total.natAbs : Int) := by
      by_cases hle : r ≤ (total.natAbs : Int)
      · exact hle
      · have hgt : (total.natAbs : Int) + 1 ≤ r := by omega
        have hmul := Int.mul_le_mul_of_nonneg_left hgt (Int.le_of_lt hdenPos)
        rw [Int.mul_add, Int.mul_one] at hmul
        have hdenGe2 : (2 : Int) ≤ ((2 ^ q.toNat : Nat) : Int) := by omega
        have hmul2 : 2 * (total.natAbs : Int) ≤ ((2 ^ q.toNat : Nat) : Int) * (total.natAbs : Int) :=
          Int.mul_le_mul_of_nonneg_right hdenGe2 (by omega)
        have hhalfLt : ((2 ^ (q.toNat - 1) : Nat) : Int) < ((2 ^ q.toNat : Nat) : Int) := by omega
        omega
    have hroundEq : rounded total q = if total < 0 then -r else r := by
      unfold rounded
      dsimp only
      rw [hclamp, ite_eq_left hqp]
    rw [hroundEq]
    by_cases hneg : total < 0
    · rw [ite_eq_left hneg]
      have htot : total = -(total.natAbs : Int) := by omega
      rw [Int.natAbs_neg]
      refine ⟨by omega, ?_⟩
      rw [Int.mul_neg]
      have hdiff : -(((2 ^ q.toNat : Nat) : Int) * r) - total =
          -(((2 ^ q.toNat : Nat) : Int) * r - (total.natAbs : Int)) := by omega
      rw [hdiff, Int.natAbs_neg]
      omega
    · rw [ite_eq_right hneg]
      have htot : total = (total.natAbs : Int) := by omega
      refine ⟨by omega, ?_⟩
      omega
  · intro hqle
    have hclamp : clampI (-q) 0 8 = -q := by
      unfold clampI
      rw [ite_eq_right (by omega), ite_eq_right (by omega)]
    have hlsh : (-q).toNat ≤ 2 := by omega
    have hpowLe : 2 ^ (-q).toNat ≤ 4 := by
      have : 2 ^ (-q).toNat ≤ 2 ^ 2 := Nat.pow_le_pow_right (by omega) hlsh
      omega
    have hroundEq : rounded total q =
        if total < 0 then -((total.natAbs : Int) * ((2 ^ (-q).toNat : Nat) : Int))
        else (total.natAbs : Int) * ((2 ^ (-q).toNat : Nat) : Int) := by
      unfold rounded
      dsimp only
      rw [hclamp, ite_eq_right (by omega : ¬ (q > 0))]
    rw [hroundEq]
    have hprod : ((total.natAbs : Int) * ((2 ^ (-q).toNat : Nat) : Int)).natAbs =
        total.natAbs * 2 ^ (-q).toNat := by
      rw [Int.natAbs_mul, Int.natAbs_natCast, Int.natAbs_natCast]
    have hle4 : total.natAbs * 2 ^ (-q).toNat ≤ 4 * total.natAbs := by
      have := Nat.mul_le_mul_left total.natAbs hpowLe
      omega
    by_cases hneg : total < 0
    · rw [ite_eq_left hneg, Int.natAbs_neg, hprod]; exact hle4
    · rw [ite_eq_right hneg, hprod]; exact hle4

/-- Exact `std/optical_tt.Wrela:16-26` first-core lane computation. -/
def firstLane (byteVal q : Int) : Int :=
  rounded (64 * byteVal) q

/-- First-core signed-32-bit safety: for any `byteAt` output (`[-128, 127]`) and valid
    shift `q ∈ [-2, 12]`, `|64 * byteVal| ≤ 8192` and `|firstLane byteVal q| ≤ 32768 ≤ 1048575`. -/
theorem first_core_i32_safe (byteVal q : Int)
    (hbLo : -128 ≤ byteVal) (hbHi : byteVal ≤ 127)
    (hqLo : -2 ≤ q) (hqHi : q ≤ 12) :
    (64 * byteVal).natAbs ≤ 8192 ∧
    (firstLane byteVal q).natAbs ≤ 32768 ∧
    -1048575 ≤ firstLane byteVal q ∧ firstLane byteVal q ≤ 1048575 := by
  have hmul : (64 * byteVal).natAbs ≤ 8192 := by omega
  obtain ⟨hpos, hnonpos⟩ := rounded_shift_bound (64 * byteVal) q hqLo hqHi
  have hbound : (firstLane byteVal q).natAbs ≤ 32768 := by
    unfold firstLane
    by_cases hqp : q > 0
    · have := (hpos hqp).1; omega
    · have := hnonpos (by omega); omega
  exact ⟨hmul, hbound, by omega, by omega⟩

/-- Exact 8-lane core dot product from `std/optical_tt.Wrela:30-37`. -/
def columnDot (x w : Fin 8 → Int) : Int :=
  x ⟨0, by decide⟩ * w ⟨0, by decide⟩ +
  x ⟨1, by decide⟩ * w ⟨1, by decide⟩ +
  x ⟨2, by decide⟩ * w ⟨2, by decide⟩ +
  x ⟨3, by decide⟩ * w ⟨3, by decide⟩ +
  x ⟨4, by decide⟩ * w ⟨4, by decide⟩ +
  x ⟨5, by decide⟩ * w ⟨5, by decide⟩ +
  x ⟨6, by decide⟩ * w ⟨6, by decide⟩ +
  x ⟨7, by decide⟩ * w ⟨7, by decide⟩

/-- Exact `std/optical_tt.Wrela:27-39` column output with `[-1048575, 1048575]` clamp. -/
def columnOut (x w : Fin 8 → Int) (q : Int) : Int :=
  clampI (rounded (columnDot x w) q) (-1048575) 1048575

private theorem mul_natAbs_le (a b : Int) (A B : Nat) (ha : a.natAbs ≤ A) (hb : b.natAbs ≤ B) :
    (a * b).natAbs ≤ A * B := by
  rw [Int.natAbs_mul]
  exact Nat.mul_le_mul ha hb

/-- Exact signed-32-bit overflow safety for `OpticalTT__column`:
    For any state vector `x` with `|x_i| ≤ 1048575` and signed-byte weights `w_i ∈ [-128, 127]`:
    1. `|columnDot x w| ≤ 8 * 128 * 1048575 = 1,073,740,800 < 2^31`,
    2. For any `1 ≤ q ≤ 12`, `|columnDot x w| + 2^(q-1) < 2^31` (rounding addition never wraps!),
    3. Clamped output `columnOut x w q` satisfies `-1048575 ≤ columnOut x w q ≤ 1048575`. -/
theorem column_acc_i32_safe (x w : Fin 8 → Int) (q : Int)
    (hx : ∀ i : Fin 8, -1048575 ≤ x i ∧ x i ≤ 1048575)
    (hw : ∀ i : Fin 8, -128 ≤ w i ∧ w i ≤ 127)
    (hqLo : -2 ≤ q) (hqHi : q ≤ 12) :
    (columnDot x w).natAbs ≤ 1073740800 ∧
    (columnDot x w).natAbs < 2 ^ 31 ∧
    (q > 0 → (columnDot x w).natAbs + 2 ^ (q.toNat - 1) < 2 ^ 31) ∧
    -1048575 ≤ columnOut x w q ∧ columnOut x w q ≤ 1048575 := by
  have hterm : ∀ i : Fin 8, (x i * w i).natAbs ≤ 1048575 * 128 := by
    intro i
    have hxi := hx i
    have hwi := hw i
    exact mul_natAbs_le (x i) (w i) 1048575 128 (by omega) (by omega)
  have h0 := hterm ⟨0, by decide⟩
  have h1 := hterm ⟨1, by decide⟩
  have h2 := hterm ⟨2, by decide⟩
  have h3 := hterm ⟨3, by decide⟩
  have h4 := hterm ⟨4, by decide⟩
  have h5 := hterm ⟨5, by decide⟩
  have h6 := hterm ⟨6, by decide⟩
  have h7 := hterm ⟨7, by decide⟩
  have hdot : (columnDot x w).natAbs ≤ 1073740800 := by
    unfold columnDot
    omega
  obtain ⟨hlo, hhi⟩ := clampI_bounds (rounded (columnDot x w) q) (-1048575) 1048575 (by omega)
  refine ⟨hdot, by omega, ?_, hlo, hhi⟩
  intro hqp
  have hq11 : q.toNat - 1 ≤ 11 := by omega
  have hpow : 2 ^ (q.toNat - 1) ≤ 2 ^ 11 := Nat.pow_le_pow_right (by omega) hq11
  omega

/-- Exact `std/optical_tt.Wrela:52-54` WTT2 core shift extraction (`k ∈ 0..5`). -/
def wtt2Shift (w1 w2 : Int) (k : Nat) : Int :=
  if k < 4 then byteAt w1 k else byteAt w2 (k - 4)

/-- Exact `std/optical_tt.Wrela:56-69` WTT2 header certificate predicate. -/
def wtt2HeaderOk (w0 w1 w2 : Int) : Bool :=
  let magicOk := w0 == WTT2_MAGIC
  let rankOk := byteAt w2 2 == 8
  let binsOk := byteAt w2 3 == 32
  let q0 := byteAt w1 0
  let q1 := byteAt w1 1
  let q2 := byteAt w1 2
  let q3 := byteAt w1 3
  let q4 := byteAt w2 0
  let q5 := byteAt w2 1
  let s0 := decide (-2 ≤ q0 ∧ q0 ≤ 12 ∧ -2 ≤ q1 ∧ q1 ≤ 12 ∧ -2 ≤ q2 ∧ q2 ≤ 12)
  let s1 := decide (-2 ≤ q3 ∧ q3 ≤ 12 ∧ -2 ≤ q4 ∧ q4 ≤ 12 ∧ -2 ≤ q5 ∧ q5 ≤ 12)
  magicOk && rankOk && binsOk && s0 && s1

/-- Exact logical characterization of `OpticalTT__wtt2_header_ok`. -/
theorem wtt2HeaderOk_iff (w0 w1 w2 : Int) :
    wtt2HeaderOk w0 w1 w2 = true ↔
      w0 = WTT2_MAGIC ∧
      byteAt w2 2 = 8 ∧
      byteAt w2 3 = 32 ∧
      ∀ k : Nat, k < 6 → -2 ≤ wtt2Shift w1 w2 k ∧ wtt2Shift w1 w2 k ≤ 12 := by
  unfold wtt2HeaderOk
  simp only [Bool.and_eq_true, beq_iff_eq, decide_eq_true_eq]
  constructor
  · rintro ⟨⟨⟨⟨hm, hr⟩, hb⟩, ⟨hq0a, hq0b, hq1a, hq1b, hq2a, hq2b⟩⟩,
            ⟨hq3a, hq3b, hq4a, hq4b, hq5a, hq5b⟩⟩
    refine ⟨hm, hr, hb, ?_⟩
    intro k hk
    match k with
    | 0 => exact ⟨hq0a, hq0b⟩
    | 1 => exact ⟨hq1a, hq1b⟩
    | 2 => exact ⟨hq2a, hq2b⟩
    | 3 => exact ⟨hq3a, hq3b⟩
    | 4 => exact ⟨hq4a, hq4b⟩
    | 5 => exact ⟨hq5a, hq5b⟩
    | n + 6 => omega
  · rintro ⟨hm, hr, hb, hall⟩
    have h0 := hall 0 (by omega)
    have h1 := hall 1 (by omega)
    have h2 := hall 2 (by omega)
    have h3 := hall 3 (by omega)
    have h4 := hall 4 (by omega)
    have h5 := hall 5 (by omega)
    exact ⟨⟨⟨⟨hm, hr⟩, hb⟩, ⟨h0.1, h0.2, h1.1, h1.2, h2.1, h2.2⟩⟩,
           ⟨h3.1, h3.2, h4.1, h4.2, h5.1, h5.2⟩⟩

/-- Apply one `OpticalTT` core (`apply_core`, 8 output lanes each from 8 packed row words). -/
def applyCore (x : Fin 8 → Int) (colWords : Fin 8 → Fin 8 → Int) (colOffsets : Fin 8 → Nat)
    (q : Int) : Fin 8 → Int :=
  fun j => columnOut x (fun i => byteAt (colWords j i) (colOffsets j)) q

/-- Full 6-core `OpticalTT` contraction (`first` + 5× `apply_core`) parameterized by
    WTT2 header words `(w1, w2)` and core word banks. -/
def evalSixCores (w1 w2 : Int) (firstWordA firstWordB : Int)
    (cores : Fin 5 → (Fin 8 → Fin 8 → Int) × (Fin 8 → Nat)) : Fin 8 → Int :=
  let x0 : Fin 8 → Int := fun j =>
    let b := if j.val < 4 then byteAt firstWordA j.val else byteAt firstWordB (j.val - 4)
    firstLane b (wtt2Shift w1 w2 0)
  let x1 := applyCore x0 (cores ⟨0, by decide⟩).1 (cores ⟨0, by decide⟩).2 (wtt2Shift w1 w2 1)
  let x2 := applyCore x1 (cores ⟨1, by decide⟩).1 (cores ⟨1, by decide⟩).2 (wtt2Shift w1 w2 2)
  let x3 := applyCore x2 (cores ⟨2, by decide⟩).1 (cores ⟨2, by decide⟩).2 (wtt2Shift w1 w2 3)
  let x4 := applyCore x3 (cores ⟨3, by decide⟩).1 (cores ⟨3, by decide⟩).2 (wtt2Shift w1 w2 4)
  applyCore x4 (cores ⟨4, by decide⟩).1 (cores ⟨4, by decide⟩).2 (wtt2Shift w1 w2 5)

/-- Full 6-core signed-32-bit overflow safety theorem: whenever `wtt2HeaderOk w0 w1 w2 = true`,
    every core shift lies in `[-2, 12]` and every output lane of `evalSixCores` stays strictly
    inside `[-1048575, 1048575]` with zero intermediate `i32` accumulator overflow. -/
theorem sixCore_pipeline_i32_safe (w0 w1 w2 firstWordA firstWordB : Int)
    (cores : Fin 5 → (Fin 8 → Fin 8 → Int) × (Fin 8 → Nat))
    (hok : wtt2HeaderOk w0 w1 w2 = true) :
    let x5 := evalSixCores w1 w2 firstWordA firstWordB cores
    (∀ k : Nat, k < 6 → -2 ≤ wtt2Shift w1 w2 k ∧ wtt2Shift w1 w2 k ≤ 12) ∧
    (∀ j : Fin 8, -1048575 ≤ x5 j ∧ x5 j ≤ 1048575) := by
  obtain ⟨_, _, _, hshifts⟩ := (wtt2HeaderOk_iff w0 w1 w2).mp hok
  have hcore : ∀ (x : Fin 8 → Int) (cw : Fin 8 → Fin 8 → Int) (co : Fin 8 → Nat) (q : Int),
      (∀ i, -1048575 ≤ x i ∧ x i ≤ 1048575) → -2 ≤ q → q ≤ 12 →
      ∀ j, -1048575 ≤ applyCore x cw co q j ∧ applyCore x cw co q j ≤ 1048575 := by
    intro x cw co q hx hqlo hqhi j
    have hs := column_acc_i32_safe x (fun i => byteAt (cw j i) (co j)) q hx
      (fun i => byteAt_i8_range (cw j i) (co j)) hqlo hqhi
    exact ⟨hs.2.2.2.1, hs.2.2.2.2⟩
  let x0 : Fin 8 → Int := fun j =>
    let b := if j.val < 4 then byteAt firstWordA j.val else byteAt firstWordB (j.val - 4)
    firstLane b (wtt2Shift w1 w2 0)
  have hx0 : ∀ j : Fin 8, -1048575 ≤ x0 j ∧ x0 j ≤ 1048575 := by
    intro j
    have hb : -128 ≤ (if j.val < 4 then byteAt firstWordA j.val else byteAt firstWordB (j.val - 4)) ∧
              (if j.val < 4 then byteAt firstWordA j.val else byteAt firstWordB (j.val - 4)) ≤ 127 := by
      split
      · exact byteAt_i8_range firstWordA j.val
      · exact byteAt_i8_range firstWordB (j.val - 4)
    have hs := first_core_i32_safe _ _ hb.1 hb.2 (hshifts 0 (by omega)).1 (hshifts 0 (by omega)).2
    exact ⟨hs.2.2.1, hs.2.2.2⟩
  have hx1 := hcore x0 (cores ⟨0, by decide⟩).1 (cores ⟨0, by decide⟩).2
    (wtt2Shift w1 w2 1) hx0 (hshifts 1 (by omega)).1 (hshifts 1 (by omega)).2
  have hx2 := hcore _ (cores ⟨1, by decide⟩).1 (cores ⟨1, by decide⟩).2
    (wtt2Shift w1 w2 2) hx1 (hshifts 2 (by omega)).1 (hshifts 2 (by omega)).2
  have hx3 := hcore _ (cores ⟨2, by decide⟩).1 (cores ⟨2, by decide⟩).2
    (wtt2Shift w1 w2 3) hx2 (hshifts 3 (by omega)).1 (hshifts 3 (by omega)).2
  have hx4 := hcore _ (cores ⟨3, by decide⟩).1 (cores ⟨3, by decide⟩).2
    (wtt2Shift w1 w2 4) hx3 (hshifts 4 (by omega)).1 (hshifts 4 (by omega)).2
  have hx5 := hcore _ (cores ⟨4, by decide⟩).1 (cores ⟨4, by decide⟩).2
    (wtt2Shift w1 w2 5) hx4 (hshifts 5 (by omega)).1 (hshifts 5 (by omega)).2
  exact ⟨hshifts, hx5⟩

/-- Exact `std/optical_tt.Wrela:72-74` terminal channel finalization. -/
def finalizeChannel (raw center defect : Int) : Int :=
  clampI (rounded raw 6 + center + clampI defect (-127) 127) 0 255

/-- Exact `std/observe_holo.Wrela:184-186` signed-byte `DefectM` residual extraction. -/
def defectDelta (dLo dHi : Int) (j : Nat) : Int :=
  if j < 4 then byteAt dLo j else byteAt dHi (j - 4)

/-- Exact `std/observe_holo.Wrela:189-203` 8-channel finalization. -/
def meraFinalize8 (x5 center : Fin 8 → Int) (dLo dHi : Int) : Fin 8 → Int :=
  fun j => finalizeChannel (x5 j) (center j) (defectDelta dLo dHi j.val)

/-- Exact `i32` overflow safety & `[0, 255]` output bounds for `OpticalTT__finalize_channel`. -/
theorem finalizeChannel_bounds_and_i32_safe (raw center defect : Int)
    (hrawLo : -1048575 ≤ raw) (hrawHi : raw ≤ 1048575)
    (hcLo : 0 ≤ center) (hcHi : center ≤ 255) :
    (rounded raw 6).natAbs ≤ 16384 ∧
    (rounded raw 6 + center + clampI defect (-127) 127).natAbs < 2 ^ 31 ∧
    0 ≤ finalizeChannel raw center defect ∧
    finalizeChannel raw center defect ≤ 255 := by
  have hrawAbs : raw.natAbs ≤ 1048575 := by omega
  have hr6 : (rounded raw 6).natAbs ≤ 16384 := by
    unfold rounded
    dsimp only
    have hclamp : clampI 6 1 20 = 6 := by decide
    rw [hclamp, ite_eq_left (by omega : (6 : Int) > 0)]
    have hdiv : (((raw.natAbs : Int) + 32) / 64).natAbs ≤ 16384 := by
      have h0 : (0 : Int) ≤ ((raw.natAbs : Int) + 32) / 64 := Int.ediv_nonneg (by omega) (by omega)
      omega
    have hpow5 : ((2 ^ (6 - 1) : Nat) : Int) = 32 := rfl
    have hpow6 : ((2 ^ 6 : Nat) : Int) = 64 := rfl
    change (if raw < 0 then -(((raw.natAbs : Int) + 32) / 64) else ((raw.natAbs : Int) + 32) / 64).natAbs ≤ 16384
    by_cases hneg : raw < 0
    · rw [ite_eq_left hneg, Int.natAbs_neg]; exact hdiv
    · rw [ite_eq_right hneg]; exact hdiv
  obtain ⟨hdLo, hdHi⟩ := clampI_bounds defect (-127) 127 (by omega)
  obtain ⟨hfLo, hfHi⟩ := clampI_bounds (rounded raw 6 + center + clampI defect (-127) 127) 0 255 (by omega)
  exact ⟨hr6, by omega, hfLo, hfHi⟩

/-- Exact `[0, 255]` output bounds & `DefectM` `[-128, 127]` range for `ObserveHolo__mera_finalize8`. -/
theorem meraFinalize8_bounds (x5 center : Fin 8 → Int) (dLo dHi : Int)
    (hx : ∀ j, -1048575 ≤ x5 j ∧ x5 j ≤ 1048575)
    (hc : ∀ j, 0 ≤ center j ∧ center j ≤ 255) :
    (∀ j : Fin 8, -128 ≤ defectDelta dLo dHi j.val ∧ defectDelta dLo dHi j.val ≤ 127) ∧
    (∀ j : Fin 8, 0 ≤ meraFinalize8 x5 center dLo dHi j ∧ meraFinalize8 x5 center dLo dHi j ≤ 255) := by
  refine ⟨?_, ?_⟩
  · intro j
    unfold defectDelta
    split
    · exact byteAt_i8_range dLo j.val
    · exact byteAt_i8_range dHi (j.val - 4)
  · intro j
    have h := finalizeChannel_bounds_and_i32_safe (x5 j) (center j) (defectDelta dLo dHi j.val)
      (hx j).1 (hx j).2 (hc j).1 (hc j).2
    exact ⟨h.2.2.1, h.2.2.2⟩

/-! ### Part 2: 3-Scale `OpticalMera` Distance Partition, `DeltaFluxGI` Coupling & Fail-Closed Fallback -/

/-- Exact `std/observe_holo.Wrela:167-169` 3-scale MERA level selector. -/
def meraSelectLevel (distQ8 farQ8 midQ8 : Int) : Int :=
  if distQ8 > farQ8 then 0 else if distQ8 > midQ8 then 1 else 2

/-- Exhaustive, strictly disjoint 3-scale distance partition (`L0 > far`, `L1 mid..far`,
    `L2 ≤ mid`, always `∈ {0, 1, 2}` for `midQ8 < farQ8`). -/
theorem meraSelectLevel_partition (distQ8 farQ8 midQ8 : Int) (hord : midQ8 < farQ8) :
    let lvl := meraSelectLevel distQ8 farQ8 midQ8
    (0 ≤ lvl ∧ lvl ≤ 2) ∧
    (lvl = 0 ↔ distQ8 > farQ8) ∧
    (lvl = 1 ↔ midQ8 < distQ8 ∧ distQ8 ≤ farQ8) ∧
    (lvl = 2 ↔ distQ8 ≤ midQ8) := by
  unfold meraSelectLevel
  dsimp only
  by_cases hfar : distQ8 > farQ8
  · rw [ite_eq_left hfar]; omega
  · rw [ite_eq_right hfar]
    by_cases hmid : distQ8 > midQ8
    · rw [ite_eq_left hmid]; omega
    · rw [ite_eq_right hmid]; omega

/-- Exact 10-bit `DeltaFlux` RGB unpackers matching `std/delta_flux.Wrela:17-19`. -/
def fluxRed (word : Int) : Int := word % 1024
def fluxGreen (word : Int) : Int := (word / 1024) % 1024
def fluxBlue (word : Int) : Int := (word / 1048576) % 1024

/-- Exact `std/observe_holo.Wrela:208-232` RGB channels after coupling `OpticalMera`
    output with `DeltaFluxGI`, solar visibility, and chlorophyll backlit SSS. -/
def coupleDeltaFluxChannels (ch : Fin 8 → Int) (fluxGi sunVis skyFill backlitQ8 : Int) :
    Int × Int × Int :=
  let rBase := ch ⟨0, by decide⟩
  let gBase := ch ⟨1, by decide⟩
  let bBase := ch ⟨2, by decide⟩
  let matSss := ch ⟨7, by decide⟩
  let isFoliage := matSss ≥ 64 ∧ matSss ≤ 191
  let sssAmt := if isFoliage then clampI (matSss - 64) 0 127 else 0
  let giR := clampI (56 + (fluxRed fluxGi * 3) / 8 + skyFill / 8) 36 256
  let giG := clampI (60 + (fluxGreen fluxGi * 3) / 8 + skyFill / 8) 38 256
  let giB := clampI (68 + (fluxBlue fluxGi * 3) / 8 + (skyFill * 3) / 16) 42 256
  let vis := clampI sunVis 0 256
  let litR := clampI ((rBase * (giR + (vis * 210) / 256)) / 256) 0 255
  let litG := clampI ((gBase * (giG + (vis * 204) / 256)) / 256) 0 255
  let litB := clampI ((bBase * (giB + (vis * 188) / 256)) / 256) 0 255
  let trans := if isFoliage then (sssAmt * clampI backlitQ8 0 256 * vis) / 32768 else 0
  let outR := clampI (litR + (trans * 136) / 256) 0 255
  let outG := clampI (litG + (trans * 196) / 256) 0 255
  let outB := clampI (litB + (trans * 42) / 256) 0 255
  (outR, outG, outB)

/-- Packed 24-bit RGB word matching `out_r | (out_g << 8) | (out_b << 16)`. -/
def packRgb24 (r g b : Nat) : Nat :=
  r ||| (g <<< 8) ||| (b <<< 16)

def coupleDeltaFluxRgb (ch : Fin 8 → Int) (fluxGi sunVis skyFill backlitQ8 : Int) : Nat :=
  let (r, g, b) := coupleDeltaFluxChannels ch fluxGi sunVis skyFill backlitQ8
  packRgb24 r.toNat g.toNat b.toNat

private theorem testBit_lt_pow2 {x k i : Nat} (hx : x < 2 ^ k) (hi : k ≤ i) :
    x.testBit i = false :=
  Nat.testBit_lt_two_pow (Nat.lt_of_lt_of_le hx (Nat.pow_le_pow_right (by omega) hi))

private theorem testBit_255 (i : Nat) : (255 : Nat).testBit i = decide (i < 8) := by
  match i with
  | 0 => decide
  | 1 => decide
  | 2 => decide
  | 3 => decide
  | 4 => decide
  | 5 => decide
  | 6 => decide
  | 7 => decide
  | n + 8 =>
    rw [decide_eq_false (by omega)]
    exact testBit_lt_pow2 (k := 8) (by decide) (by omega)

private theorem packRgb24_roundtrip (a b c : Nat) (ha : a < 256) (hb : b < 256) (hc : c < 256) :
    let w := packRgb24 a b c
    (w &&& 255) = a ∧
    ((w >>> 8) &&& 255) = b ∧
    ((w >>> 16) &&& 255) = c ∧
    w < 2 ^ 24 := by
  dsimp only [packRgb24]
  have ha8 : a < 2 ^ 8 := ha
  have hb8 : b < 2 ^ 8 := hb
  have hc8 : c < 2 ^ 8 := hc
  refine ⟨?_, ?_, ?_, ?_⟩
  · apply Nat.eq_of_testBit_eq; intro i
    simp only [Nat.testBit_and, Nat.testBit_or, Nat.testBit_shiftLeft, testBit_255]
    by_cases h : i < 8
    · have h8 : decide (8 ≤ i) = false := decide_eq_false (by omega)
      have h16 : decide (16 ≤ i) = false := decide_eq_false (by omega)
      simp [h, h8, h16]
    · simp [h, testBit_lt_pow2 (i := i) ha8 (by omega)]
  · apply Nat.eq_of_testBit_eq; intro i
    simp only [Nat.testBit_and, Nat.testBit_shiftRight, Nat.testBit_or, Nat.testBit_shiftLeft, testBit_255]
    by_cases h : i < 8
    · have h1 : a.testBit (8 + i) = false := testBit_lt_pow2 (i := 8 + i) ha8 (by omega)
      have h16 : decide (16 ≤ 8 + i) = false := decide_eq_false (by omega)
      simp [h, h1, h16]
    · simp [h, testBit_lt_pow2 (i := i) hb8 (by omega)]
  · apply Nat.eq_of_testBit_eq; intro i
    simp only [Nat.testBit_and, Nat.testBit_shiftRight, Nat.testBit_or, Nat.testBit_shiftLeft, testBit_255]
    by_cases h : i < 8
    · have h1 : a.testBit (16 + i) = false := testBit_lt_pow2 (i := 16 + i) ha8 (by omega)
      have h2 : b.testBit (16 + i - 8) = false := testBit_lt_pow2 (i := 16 + i - 8) hb8 (by omega)
      simp [h, h1, h2]
    · simp [h, testBit_lt_pow2 (i := i) hc8 (by omega)]
  · have hshift : ∀ x m : Nat, x < 2 ^ 8 → (x <<< m) < 2 ^ (8 + m) := by
      intro x m hx; rw [Nat.shiftLeft_eq, Nat.pow_add]
      exact Nat.mul_lt_mul_of_pos_right hx (Nat.two_pow_pos m)
    have ha24 : a < 2 ^ 24 := by omega
    have hb24 : (b <<< 8) < 2 ^ 24 := Nat.lt_of_lt_of_le (hshift b 8 hb8) (by decide)
    have hc24 : (c <<< 16) < 2 ^ 24 := Nat.lt_of_lt_of_le (hshift c 16 hc8) (by decide)
    exact Nat.or_lt_two_pow (Nat.or_lt_two_pow ha24 hb24) hc24

/-- Exact signed-32-bit safety, `[0, 255]` channel bounds, and exact 24-bit bitwise
    channel extraction for `ObserveHolo__couple_delta_flux_rgb`. -/
theorem coupleDeltaFluxRgb_bounds_and_i32_safe (ch : Fin 8 → Int)
    (fluxGi sunVis skyFill backlitQ8 : Int) :
    let (r, g, b) := coupleDeltaFluxChannels ch fluxGi sunVis skyFill backlitQ8
    let packed := coupleDeltaFluxRgb ch fluxGi sunVis skyFill backlitQ8
    0 ≤ r ∧ r ≤ 255 ∧ 0 ≤ g ∧ g ≤ 255 ∧ 0 ≤ b ∧ b ≤ 255 ∧
    (packed &&& 255) = r.toNat ∧
    ((packed >>> 8) &&& 255) = g.toNat ∧
    ((packed >>> 16) &&& 255) = b.toNat ∧
    packed < 2 ^ 24 := by
  have hch : 0 ≤ (coupleDeltaFluxChannels ch fluxGi sunVis skyFill backlitQ8).1 ∧
             (coupleDeltaFluxChannels ch fluxGi sunVis skyFill backlitQ8).1 ≤ 255 ∧
             0 ≤ (coupleDeltaFluxChannels ch fluxGi sunVis skyFill backlitQ8).2.1 ∧
             (coupleDeltaFluxChannels ch fluxGi sunVis skyFill backlitQ8).2.1 ≤ 255 ∧
             0 ≤ (coupleDeltaFluxChannels ch fluxGi sunVis skyFill backlitQ8).2.2 ∧
             (coupleDeltaFluxChannels ch fluxGi sunVis skyFill backlitQ8).2.2 ≤ 255 := by
    unfold coupleDeltaFluxChannels
    dsimp only
    exact ⟨(clampI_bounds _ 0 255 (by omega)).1, (clampI_bounds _ 0 255 (by omega)).2,
           (clampI_bounds _ 0 255 (by omega)).1, (clampI_bounds _ 0 255 (by omega)).2,
           (clampI_bounds _ 0 255 (by omega)).1, (clampI_bounds _ 0 255 (by omega)).2⟩
  obtain ⟨hr0, hr1, hg0, hg1, hb0, hb1⟩ := hch
  dsimp only [coupleDeltaFluxRgb]
  obtain ⟨h1, h2, h3, h4⟩ := packRgb24_roundtrip
    (coupleDeltaFluxChannels ch fluxGi sunVis skyFill backlitQ8).1.toNat
    (coupleDeltaFluxChannels ch fluxGi sunVis skyFill backlitQ8).2.1.toNat
    (coupleDeltaFluxChannels ch fluxGi sunVis skyFill backlitQ8).2.2.toNat
    (by omega) (by omega) (by omega)
  exact ⟨hr0, hr1, hg0, hg1, hb0, hb1, h1, h2, h3, h4⟩

/-- Exact `std/observe_holo.Wrela:172-174` runtime certificate gate. -/
def meraCertOk (w0 w1 w2 matSss : Int) (occClear : Bool) : Bool :=
  wtt2HeaderOk w0 w1 w2 && occClear && (matSss != 255)

/-- Fail-closed runtime holographic RGB selector: evaluates `coupleDeltaFluxRgb` ONLY
    when `meraCertOk` holds; otherwise returns `exactRgb` bit-for-bit. -/
def meraRgbOrFallback (w0 w1 w2 : Int) (ch : Fin 8 → Int) (occClear : Bool)
    (fluxGi sunVis skyFill backlitQ8 exactRgb : Int) : Int :=
  if meraCertOk w0 w1 w2 (ch ⟨7, by decide⟩) occClear then
    ((coupleDeltaFluxRgb ch fluxGi sunVis skyFill backlitQ8 : Nat) : Int)
  else
    exactRgb

/-- **Fail-Closed Fallback Equivalence Theorem**:
    Whenever WTT2 magic, rank, bins, ANY of the 6 core shifts `∉ [-2, 12]`, dynamic
    occluder clearance (`occClear = false`), OR the lane-7 uncertified sentinel (`ch 7 = 255`)
    fails, `meraCertOk = false` and `meraRgbOrFallback` returns `exactRgb` **BIT-FOR-BIT**! -/
theorem mera_fail_closed_fallback_exact (w0 w1 w2 : Int) (ch : Fin 8 → Int) (occClear : Bool)
    (fluxGi sunVis skyFill backlitQ8 exactRgb : Int)
    (hfail : w0 ≠ WTT2_MAGIC ∨
             byteAt w2 2 ≠ 8 ∨
             byteAt w2 3 ≠ 32 ∨
             (∃ k : Nat, k < 6 ∧ (wtt2Shift w1 w2 k < -2 ∨ wtt2Shift w1 w2 k > 12)) ∨
             occClear = false ∨
             ch ⟨7, by decide⟩ = 255) :
    meraCertOk w0 w1 w2 (ch ⟨7, by decide⟩) occClear = false ∧
    meraRgbOrFallback w0 w1 w2 ch occClear fluxGi sunVis skyFill backlitQ8 exactRgb = exactRgb := by
  have hcert : meraCertOk w0 w1 w2 (ch ⟨7, by decide⟩) occClear = false := by
    unfold meraCertOk
    rcases hfail with hmag | hrk | hbn | ⟨k, hk, hsh⟩ | hocc | hsent
    · have hw : wtt2HeaderOk w0 w1 w2 = false := by
        cases h : wtt2HeaderOk w0 w1 w2 with
        | false => rfl
        | true => exact False.elim (hmag ((wtt2HeaderOk_iff w0 w1 w2).mp h).1)
      simp [hw]
    · have hw : wtt2HeaderOk w0 w1 w2 = false := by
        cases h : wtt2HeaderOk w0 w1 w2 with
        | false => rfl
        | true => exact False.elim (hrk ((wtt2HeaderOk_iff w0 w1 w2).mp h).2.1)
      simp [hw]
    · have hw : wtt2HeaderOk w0 w1 w2 = false := by
        cases h : wtt2HeaderOk w0 w1 w2 with
        | false => rfl
        | true => exact False.elim (hbn ((wtt2HeaderOk_iff w0 w1 w2).mp h).2.2.1)
      simp [hw]
    · have hw : wtt2HeaderOk w0 w1 w2 = false := by
        cases h : wtt2HeaderOk w0 w1 w2 with
        | false => rfl
        | true =>
          have hb := ((wtt2HeaderOk_iff w0 w1 w2).mp h).2.2.2 k hk
          omega
      simp [hw]
    · simp [hocc]
    · rw [hsent]; simp
  exact ⟨hcert, by unfold meraRgbOrFallback; rw [hcert]; rfl⟩

/-- Exact equivalence matching M7's `q0 = 13` == `w0 = 0` == `lane7 = 255` == `exactRgb`
    runtime fail-closed test: any corrupt shift, corrupt magic, or uncertified sentinel
    produces bit-identical `exactRgb`. -/
theorem mera_corrupt_shift_eq_corrupt_magic_fallback
    (w1Bad w2Good w1Good w2Valid : Int) (ch chSent : Fin 8 → Int) (occClear : Bool)
    (fluxGi sunVis skyFill backlitQ8 exactRgb : Int)
    (hq0Bad : wtt2Shift w1Bad w2Good 0 = 13)
    (hsent : chSent ⟨7, by decide⟩ = 255) :
    meraRgbOrFallback WTT2_MAGIC w1Bad w2Good ch occClear fluxGi sunVis skyFill backlitQ8 exactRgb =
      meraRgbOrFallback 0 w1Good w2Valid ch occClear fluxGi sunVis skyFill backlitQ8 exactRgb ∧
    meraRgbOrFallback WTT2_MAGIC w1Bad w2Good ch occClear fluxGi sunVis skyFill backlitQ8 exactRgb =
      meraRgbOrFallback WTT2_MAGIC w1Good w2Valid chSent occClear fluxGi sunVis skyFill backlitQ8 exactRgb ∧
    meraRgbOrFallback WTT2_MAGIC w1Bad w2Good ch occClear fluxGi sunVis skyFill backlitQ8 exactRgb = exactRgb := by
  have h1 := (mera_fail_closed_fallback_exact WTT2_MAGIC w1Bad w2Good ch occClear
    fluxGi sunVis skyFill backlitQ8 exactRgb
    (Or.inr (Or.inr (Or.inr (Or.inl ⟨0, by omega, Or.inr (by omega)⟩))))).2
  have h2 := (mera_fail_closed_fallback_exact 0 w1Good w2Valid ch occClear
    fluxGi sunVis skyFill backlitQ8 exactRgb (Or.inl (by decide))).2
  have h3 := (mera_fail_closed_fallback_exact WTT2_MAGIC w1Good w2Valid chSent occClear
    fluxGi sunVis skyFill backlitQ8 exactRgb (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr hsent)))))).2
  rw [h1, h2, h3]
  exact ⟨rfl, rfl, rfl⟩

/-- Bridge directly into `WrelaIR.OpticalMeraCert.evalHoloCell`:
    lifting `meraCertOk` into `HoloCellCert.certified` guarantees:
    1. For ANY valid `OpticalMeraCert`, final-channel `L∞` RGB error is `≤ 2` LSBs.
    2. Whenever `meraCertOk = false` (bad header/shift/occluder/sentinel `255`),
       `evalHoloCell` reproduces `exactRgb` BIT-FOR-BIT (`fnv1a64` identical, `L∞ = 0`). -/
theorem mera_refines_opticalMeraCert (cert : OpticalMeraCert)
    (hcertOk : checkOpticalMeraCert cert = true)
    (w0 w1 w2 matSss : Int) (occClear : Bool)
    (s9 : S9DepState) (certEpoch maxErr : Nat) (exactRgb approxRgb : List UInt8) :
    let cell : HoloCellCert := ⟨meraCertOk w0 w1 w2 matSss occClear, certEpoch, maxErr, approxRgb⟩
    rgbLInfDist (evalHoloCell exactRgb s9 cell cert.deltaLsb) exactRgb ≤ MAX_HOLO_DELTA_LSB ∧
    (meraCertOk w0 w1 w2 matSss occClear = false →
      evalHoloCell exactRgb s9 cell cert.deltaLsb = exactRgb ∧
      fnv1a64 (evalHoloCell exactRgb s9 cell cert.deltaLsb) = fnv1a64 exactRgb ∧
      rgbLInfDist (evalHoloCell exactRgb s9 cell cert.deltaLsb) exactRgb = 0) := by
  let cell : HoloCellCert := ⟨meraCertOk w0 w1 w2 matSss occClear, certEpoch, maxErr, approxRgb⟩
  refine ⟨holo_certified_2lsb_bound cert hcertOk exactRgb s9 cell, ?_⟩
  intro hfalse
  exact holo_dynamic_excursion_exact_fallback exactRgb s9 cell cert.deltaLsb (Or.inl hfalse)

/-- Sufficiency via `WrelaVerify.History.Sufficient`: on any input whose `meraCertOk = false`,
    `exactRgb` alone is `Sufficient` for `meraRgbOrFallback` (zero dependence on corrupted
    WTT2 header words, `OpticalTT` lanes, or `DeltaFlux` inputs!). -/
theorem mera_fallback_sufficient_for_exact
    (w0 w1 w2 : Int) (occClear : Bool) (fluxGi sunVis skyFill backlitQ8 : Int)
    (hbad : w0 ≠ WTT2_MAGIC ∨ byteAt w2 2 ≠ 8 ∨ byteAt w2 3 ≠ 32 ∨
            (∃ k : Nat, k < 6 ∧ (wtt2Shift w1 w2 k < -2 ∨ wtt2Shift w1 w2 k > 12)) ∨
            occClear = false) :
    Sufficient (fun p : (Fin 8 → Int) × Int => p.2)
      (fun p : (Fin 8 → Int) × Int =>
        meraRgbOrFallback w0 w1 w2 p.1 occClear fluxGi sunVis skyFill backlitQ8 p.2) := by
  intro a b heq
  dsimp only at heq ⊢
  have ha := (mera_fail_closed_fallback_exact w0 w1 w2 a.1 occClear
    fluxGi sunVis skyFill backlitQ8 a.2 (by rcases hbad with h|h|h|h|h <;> simp [h])).2
  have hb := (mera_fail_closed_fallback_exact w0 w1 w2 b.1 occClear
    fluxGi sunVis skyFill backlitQ8 b.2 (by rcases hbad with h|h|h|h|h <;> simp [h])).2
  rw [ha, hb, heq]

/-! ### Part 3: Concrete Inhabited Witnesses & Sharp Negative Controls -/

/-- Pack 4 signed bytes in `[-128, 127]` into a non-negative 32-bit word matching
    `std/observe_holo.Wrela:12-17` (`pack_i8x4`). -/
def packI8x4 (b0 b1 b2 b3 : Int) : Int :=
  (b0 % 256) + (b1 % 256) * 256 + (b2 % 256) * 65536 + (b3 % 256) * 16777216

def validW1 : Int := packI8x4 4 5 6 6
def validW2 : Int := packI8x4 5 6 8 32
def corruptShiftW1 : Int := packI8x4 13 5 6 6
def corruptNegShiftW1 : Int := packI8x4 (-3) 5 6 6

def sampleChOpaque : Fin 8 → Int := fun j =>
  match j.val with
  | 0 => 140
  | 1 => 112
  | 2 => 84
  | _ => 0

def sampleChFoliage : Fin 8 → Int := fun j =>
  match j.val with
  | 0 => 72
  | 1 => 148
  | 2 => 54
  | 7 => 128
  | _ => 0

def sampleChSentinel : Fin 8 → Int := fun j =>
  if j.val = 7 then 255 else sampleChOpaque j

/-- Negative control 1: corrupt shift `q0 = 13` (and `q0 = -3`) rejected by `wtt2HeaderOk`
    and `meraCertOk`, falling back bit-for-bit to `exactRgb`. -/
theorem neg_corrupt_shift_q0_13_rejected :
    wtt2Shift corruptShiftW1 validW2 0 = 13 ∧
    wtt2Shift corruptNegShiftW1 validW2 0 = -3 ∧
    wtt2HeaderOk WTT2_MAGIC corruptShiftW1 validW2 = false ∧
    wtt2HeaderOk WTT2_MAGIC corruptNegShiftW1 validW2 = false ∧
    meraRgbOrFallback WTT2_MAGIC corruptShiftW1 validW2 sampleChOpaque true 0 256 128 0 0x123456 = 0x123456 ∧
    meraRgbOrFallback WTT2_MAGIC corruptNegShiftW1 validW2 sampleChOpaque true 0 256 128 0 0x123456 = 0x123456 := by
  decide

/-- Negative control 2: corrupt magic `w0 = 0` rejected and bit-identical to `q0 = 13` fallback. -/
theorem neg_corrupt_magic_w0_0_rejected :
    wtt2HeaderOk 0 validW1 validW2 = false ∧
    meraRgbOrFallback 0 validW1 validW2 sampleChOpaque true 0 256 128 0 0x123456 = 0x123456 ∧
    meraRgbOrFallback WTT2_MAGIC corruptShiftW1 validW2 sampleChOpaque true 0 256 128 0 0x123456 =
      meraRgbOrFallback 0 validW1 validW2 sampleChOpaque true 0 256 128 0 0x123456 := by
  decide

/-- Negative control 3: valid WTT2 header + `occClear = true` + uncertified sentinel `lane7 = 255`
    is rejected (`meraCertOk = false`) and falls back bit-for-bit to `exactRgb`. -/
theorem neg_lane7_sentinel_255_rejected :
    wtt2HeaderOk WTT2_MAGIC validW1 validW2 = true ∧
    meraCertOk WTT2_MAGIC validW1 validW2 (sampleChSentinel ⟨7, by decide⟩) true = false ∧
    meraRgbOrFallback WTT2_MAGIC validW1 validW2 sampleChSentinel true 0 256 128 0 0x654321 = 0x654321 := by
  decide

/-- Negative control 4 (uncharged fallback work budget violation, `VERIFICATION_BACKLOG.md:77`):
    when a burst of fallback rays (triggered by `q0 = 13` / `lane7 = 255`) pushes true
    `totalFrameWork` above `workBudget = 500`, `checkOpticalResourceBudget` REJECTS (`false`),
    whereas `buggyUnchargedFallback` falsely reports `totalFrameWork ≤ workBudget`! -/
theorem neg_uncharged_fallback_budget_violation :
    let tightLedger : OpticalResourceLedger :=
      { witnessResourceLedger with workBudget := 500 }
    let burstCharges : List CellWorkCharge :=
      [ ⟨true, 80, 320⟩, ⟨true, 80, 320⟩ ]
    checkOpticalResourceBudget tightLedger burstCharges = false ∧
    totalFrameWork (chargeCells tightLedger burstCharges) = 800 ∧
    totalFrameWork (buggyUnchargedFallback tightLedger burstCharges) = 160 ∧
    totalFrameWork (buggyUnchargedFallback tightLedger burstCharges) ≤ tightLedger.workBudget ∧
    tightLedger.workBudget < totalFrameWork (chargeCells tightLedger burstCharges) := by
  decide

/-- Positive inhabited witness exercising valid WTT2 header (`844387415`, `rank = 8`, `bins = 32`,
    shifts `[4, 5, 6, 6, 5, 6]`), all 3 `meraSelectLevel` bands (`L0/L1/L2`), `finalizeChannel`,
    opaque & backlit-foliage `coupleDeltaFluxRgb`, and `meraCertOk = true`. -/
theorem witness_optical_mera_refinement_positive :
    wtt2HeaderOk WTT2_MAGIC validW1 validW2 = true ∧
    meraCertOk WTT2_MAGIC validW1 validW2 (sampleChFoliage ⟨7, by decide⟩) true = true ∧
    meraSelectLevel 4000 3840 512 = 0 ∧
    meraSelectLevel 1024 3840 512 = 1 ∧
    meraSelectLevel 256 3840 512 = 2 ∧
    finalizeChannel 6400 100 (-2) = 198 ∧
    coupleDeltaFluxRgb sampleChOpaque 0 256 128 0 < 2 ^ 24 ∧
    coupleDeltaFluxRgb sampleChFoliage 0 256 128 256 < 2 ^ 24 ∧
    coupleDeltaFluxRgb sampleChFoliage 0 256 128 256 ≠
      coupleDeltaFluxRgb sampleChFoliage 0 256 128 0 := by
  decide

end WrelaVerify.OpticalMeraRefinement
