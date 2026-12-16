/-
  Phase 42 §5.3 — Certified Runtime Holographic `ObservePipe` (`OpticalMeraCert`).

  STRICT LAYER RULE (`WrelaIR`, Layer 2):
  Imports ONLY `Std`, `WrelaCore.*`, and `WrelaIR.*` (NEVER `WrelaBackends.*` or `WrelaVerify.*`).

  Proves:
  1. Certified `OpticalTT` / 3-scale `OpticalMera` core bounds (`i8` range `[-128, 127]`,
     `workgroupSramBytes ≤ 16,384 B`, `packedDotsPerRay ≤ 96`, `deltaLsb ≤ 2`).
  2. Runtime holographic `ObservePipe` final-channel `L∞` RGB error bound (`≤ deltaLsb ≤ 2`)
     and S5 integer enclosure midpoint bound (`U - L ≤ 2*ε → |mid - r| ≤ ε`).
  3. Dynamic excursion & S9 invalidation exact-fallback soundness: whenever a cell exceeds
     its certified bound, is uncertified, triggers dynamic excursion, or S9 invalidation fires
     (stale epoch / moved occluder / changed light), fallback reproduces exact raymarch
     bit-for-bit (`evalHoloCell = exactRgb`, `fnv1a64` identical, `L∞ = 0`).
  4. Agent sensor path (`deltaLsb = 0`) is unconditionally exact, and paired `ScanoutCert`
     execution preserves `m'.state = m.state` and `stateHash m' = stateHash m`.
  5. Complete resource accounting conservation charging cores, indices, LUTs, residuals,
     certificates, fast-path work, and exact fallback work with zero uncharged cost.

  Every theorem has inhabited positive witnesses and concrete negative counterexamples.
  Zero forbidden TCB tokens.
-/
import Std
import WrelaCore.Cert
import WrelaIR.ParObserve

namespace WrelaIR.OpticalMeraCert

open WrelaCore
open WrelaLang
open WrelaIR

/-! ## 1. `OpticalTT` Core Bounds & 3-Scale `OpticalMera` Certificate -/

/-- Maximum permitted WGSL `var<workgroup>` SRAM budget (`16,384 B`). -/
def MAX_HOLO_SRAM_BYTES : Nat := 16384

/-- Maximum permitted human display perceptual `L∞` channel error (`2` RGB LSBs). -/
def MAX_HOLO_DELTA_LSB : Nat := 2

/-- Maximum packed dot operations per rank-8 `OpticalTT` contraction (§5.5 exit gate). -/
def MAX_PACKED_DOTS_PER_RAY : Nat := 96

/-- Exact raw byte footprint of 6 rank-8 `n = 32` `i8` TT cores (`1×32×8 + 5×8×32×8`). -/
def RAW_TT6_CORE_BYTES : Nat := 10496

/-- One quantized `i8` tensor-train core `G_k` with per-core Q-shift scale. -/
structure OpticalTTCore where
  modeIdx : Nat
  rankLeft : Nat
  bins : Nat
  rankRight : Nat
  qShift : Nat
  weights : List Int
  deriving Repr, DecidableEq, BEq, Inhabited

/-- Check that every weight in `core` fits inside signed `i8` (`[-128, 127]`) and rank ≤ 8. -/
def checkTTCore (core : OpticalTTCore) : Bool :=
  decide (0 < core.rankLeft ∧ core.rankLeft ≤ 8) &&
  decide (0 < core.rankRight ∧ core.rankRight ≤ 8) &&
  decide (0 < core.bins ∧ core.bins ≤ 32) &&
  decide (core.qShift ≤ 15) &&
  !core.weights.isEmpty &&
  core.weights.all (fun w => decide (-128 ≤ w ∧ w ≤ 127))

/-- 3-scale `OpticalMera` runtime schedule certificate (Level 0 Far, Level 1 Mid, Level 2 Close). -/
structure OpticalMeraCert where
  level : Nat              -- 0 = Far (>15m), 1 = Mid (2..15m), 2 = Close (<2m)
  cores : List OpticalTTCore
  workgroupSramBytes : Nat
  packedDotsPerRay : Nat
  deltaLsb : Nat
  coreBytes : Nat
  indexBytes : Nat
  lutBytes : Nat
  residualBytes : Nat
  certBytes : Nat
  deriving Repr, DecidableEq, BEq, Inhabited

/-- Kernel validity predicate for an `OpticalMeraCert`. -/
def ValidOpticalMeraCert (c : OpticalMeraCert) : Prop :=
  c.level ≤ 2 ∧
  c.cores.length = 6 ∧
  (∀ core ∈ c.cores, checkTTCore core = true) ∧
  c.workgroupSramBytes ≤ MAX_HOLO_SRAM_BYTES ∧
  c.packedDotsPerRay ≤ MAX_PACKED_DOTS_PER_RAY ∧
  c.deltaLsb ≤ MAX_HOLO_DELTA_LSB ∧
  c.coreBytes ≤ RAW_TT6_CORE_BYTES

/-- Decidable Boolean checker for `OpticalMeraCert`. -/
def checkOpticalMeraCert (c : OpticalMeraCert) : Bool :=
  decide (c.level ≤ 2) &&
  decide (c.cores.length == 6) &&
  c.cores.all checkTTCore &&
  decide (c.workgroupSramBytes ≤ MAX_HOLO_SRAM_BYTES) &&
  decide (c.packedDotsPerRay ≤ MAX_PACKED_DOTS_PER_RAY) &&
  decide (c.deltaLsb ≤ MAX_HOLO_DELTA_LSB) &&
  decide (c.coreBytes ≤ RAW_TT6_CORE_BYTES)

/-- **Theorem 1 (`optical_sram_and_core_bounds_sound`)**:
    Acceptance by `checkOpticalMeraCert` guarantees `ValidOpticalMeraCert` — including
    `workgroupSramBytes ≤ 16,384 B`, `packedDotsPerRay ≤ 96`, `deltaLsb ≤ 2`, and
    all 6 `OpticalTT` cores within signed `i8` bounds `[-128, 127]`. -/
theorem optical_sram_and_core_bounds_sound (c : OpticalMeraCert)
    (hok : checkOpticalMeraCert c = true) : ValidOpticalMeraCert c := by
  unfold checkOpticalMeraCert at hok
  simp only [Bool.and_eq_true, decide_eq_true_eq, beq_iff_eq, List.all_eq_true] at hok
  obtain ⟨⟨⟨⟨⟨⟨hlvl, hlen⟩, hcores⟩, hsram⟩, hdots⟩, hdelta⟩, hbytes⟩ := hok
  exact ⟨hlvl, hlen, hcores, hsram, hdots, hdelta, hbytes⟩

/-! ## 2. S9 Invalidation, Dynamic Excursion, & Final-Channel Error Bound -/

/-- S9 dependency & dynamic excursion state evaluated for the current frame/tile. -/
structure S9DepState where
  currentEpoch : Nat
  occluderMoved : Bool
  lightChanged : Bool
  excursionDetected : Bool
  deriving Repr, DecidableEq, BEq, Inhabited

/-- Per-cell holographic certificate paired with candidate `RGB8` bytes. -/
structure HoloCellCert where
  certified : Bool
  certEpoch : Nat
  maxErrLsb : Nat
  approxRgb : List UInt8
  deriving Repr, DecidableEq, BEq, Inhabited

/-- S9 invalidation predicate: true iff epoch went stale, an occluder moved, or lighting changed. -/
def s9Invalidated (s9 : S9DepState) (cell : HoloCellCert) : Bool :=
  (cell.certEpoch != s9.currentEpoch) || s9.occluderMoved || s9.lightChanged

/-- A holographic cell is admissible for bounded fast-path evaluation ONLY when:
    1. `cell.certified = true`,
    2. S9 invalidation has NOT fired (`s9Invalidated s9 cell = false`),
    3. no dynamic excursion is flagged (`s9.excursionDetected = false`), and
    4. the cell's certified error bound satisfies `cell.maxErrLsb ≤ deltaLsb`. -/
def holoCellValid (s9 : S9DepState) (cell : HoloCellCert) (deltaLsb : Nat) : Bool :=
  cell.certified &&
  !s9Invalidated s9 cell &&
  !s9.excursionDetected &&
  decide (cell.maxErrLsb ≤ deltaLsb)

/-- Certified runtime holographic cell evaluator:
    - If `deltaLsb == 0` (exact or agent sensor mode): returns `exactRgb` directly.
    - If `holoCellValid s9 cell deltaLsb` holds and lengths match: applies per-channel
      `defectMSelectByte` guard (which itself falls back per-channel if any candidate byte
      exceeds `±deltaLsb`).
    - Otherwise (uncertified cell, exceeded bound, dynamic excursion, or S9 invalidation):
      falls back to `exactRgb` **bit-for-bit**! -/
def evalHoloCell (exactRgb : List UInt8) (s9 : S9DepState) (cell : HoloCellCert)
    (deltaLsb : Nat) : List UInt8 :=
  if deltaLsb == 0 then
    exactRgb
  else if holoCellValid s9 cell deltaLsb && (cell.approxRgb.length == exactRgb.length) then
    List.zipWith (fun r c => defectMSelectByte r c deltaLsb) exactRgb cell.approxRgb
  else
    exactRgb

private theorem maxFold_le (bound : Nat) (xs : List Nat) (init : Nat)
    (h0 : init ≤ bound) (hall : ∀ x ∈ xs, x ≤ bound) :
    xs.foldl max init ≤ bound := by
  induction xs generalizing init with
  | nil => exact h0
  | cons x rest ih =>
    simp only [List.foldl_cons]
    have hx := hall x (List.mem_cons_self ..)
    exact ih (max init x) (Nat.max_le.mpr ⟨h0, hx⟩)
      (fun y hy => hall y (List.mem_cons_of_mem _ hy))

private theorem rgbLInfDist_self (xs : List UInt8) : rgbLInfDist xs xs = 0 := by
  unfold rgbLInfDist
  have hzero : ∀ v ∈ List.zipWith
      (fun x y : UInt8 => Int.natAbs ((x.toNat : Int) - (y.toNat : Int))) xs xs, v = 0 := by
    induction xs with
    | nil => intro v hv; cases hv
    | cons x rest ih =>
      intro v hv
      simp only [List.zipWith_cons_cons, List.mem_cons] at hv
      rcases hv with rfl | htl
      · simp
      · exact ih v htl
  have hle := maxFold_le 0 _ 0 (Nat.le_refl 0) (fun v hv => by rw [hzero v hv]; exact Nat.le_refl 0)
  omega

private theorem rgbLInfDist_defectM_le (rs cs : List UInt8) (deltaLsb : Nat) :
    rgbLInfDist (List.zipWith (fun r c => defectMSelectByte r c deltaLsb) rs cs) rs ≤ deltaLsb := by
  unfold rgbLInfDist
  apply maxFold_le deltaLsb _ 0 (Nat.zero_le deltaLsb)
  intro v hv
  have hzip : ∀ (as bs : List UInt8),
      ∀ u ∈ List.zipWith (fun x y : UInt8 => Int.natAbs ((x.toNat : Int) - (y.toNat : Int)))
        (List.zipWith (fun r c => defectMSelectByte r c deltaLsb) as bs) as, u ≤ deltaLsb := by
    intro as
    induction as with
    | nil => intro bs u hu; cases bs <;> cases hu
    | cons a atail iha =>
      intro bs u hu
      cases bs with
      | nil => cases hu
      | cons b btail =>
        simp only [List.zipWith_cons_cons, List.mem_cons] at hu
        rcases hu with rfl | htl
        · exact defectMSelectByte_bound a b deltaLsb
        · exact iha btail u htl
  exact hzip rs cs v hv

/-- **Theorem 2 (`holo_final_channel_error_bound`)**:
    For ANY exact raymarch RGB output `exactRgb`, ANY S9 state `s9`, ANY holographic cell
    certificate `cell`, and ANY tolerance `deltaLsb`:
    1. Output length equals `exactRgb.length`.
    2. Final-channel `L∞` distance against exact raymarch is ALWAYS `≤ deltaLsb`. -/
theorem holo_final_channel_error_bound (exactRgb : List UInt8) (s9 : S9DepState)
    (cell : HoloCellCert) (deltaLsb : Nat) :
    let out := evalHoloCell exactRgb s9 cell deltaLsb
    out.length = exactRgb.length ∧ rgbLInfDist out exactRgb ≤ deltaLsb := by
  unfold evalHoloCell
  dsimp only
  split
  · exact ⟨rfl, by rw [rgbLInfDist_self]; exact Nat.zero_le _⟩
  · split
    · rename_i hok
      simp only [Bool.and_eq_true, beq_iff_eq] at hok
      refine ⟨?_, rgbLInfDist_defectM_le exactRgb cell.approxRgb deltaLsb⟩
      rw [List.length_zipWith, hok.2, Nat.min_self]
    · exact ⟨rfl, by rw [rgbLInfDist_self]; exact Nat.zero_le _⟩

/-- **Theorem 3 (`holo_certified_2lsb_bound`)**:
    For any valid `OpticalMeraCert`, the holographic final-channel error is guaranteed `≤ 2` RGB LSBs. -/
theorem holo_certified_2lsb_bound (cert : OpticalMeraCert) (hok : checkOpticalMeraCert cert = true)
    (exactRgb : List UInt8) (s9 : S9DepState) (cell : HoloCellCert) :
    rgbLInfDist (evalHoloCell exactRgb s9 cell cert.deltaLsb) exactRgb ≤ MAX_HOLO_DELTA_LSB := by
  have hv := optical_sram_and_core_bounds_sound cert hok
  have hb := (holo_final_channel_error_bound exactRgb s9 cell cert.deltaLsb).2
  exact Nat.le_trans hb hv.2.2.2.2.2.1

/-- **Theorem 4 (`holo_dynamic_excursion_exact_fallback`)**:
    Whenever a cell is uncertified, exceeds its certified bound (`deltaLsb < cell.maxErrLsb`),
    triggers dynamic excursion (`s9.excursionDetected = true`), OR S9 invalidation fires
    (`cell.certEpoch ≠ s9.currentEpoch ∨ s9.occluderMoved = true ∨ s9.lightChanged = true`),
    `evalHoloCell` reproduces `exactRgb` **BIT-FOR-BIT** (with identical `fnv1a64` frame hash
    and `rgbLInfDist = 0`)! -/
theorem holo_dynamic_excursion_exact_fallback (exactRgb : List UInt8) (s9 : S9DepState)
    (cell : HoloCellCert) (deltaLsb : Nat)
    (htrig : cell.certified = false ∨ deltaLsb < cell.maxErrLsb ∨
             s9.excursionDetected = true ∨ cell.certEpoch ≠ s9.currentEpoch ∨
             s9.occluderMoved = true ∨ s9.lightChanged = true) :
    let out := evalHoloCell exactRgb s9 cell deltaLsb
    out = exactRgb ∧ fnv1a64 out = fnv1a64 exactRgb ∧ rgbLInfDist out exactRgb = 0 := by
  have hinvalid : holoCellValid s9 cell deltaLsb = false := by
    unfold holoCellValid s9Invalidated
    rcases htrig with hunc | herr | hexc | hepoch | hocc | hlight
    · simp [hunc]
    · have hdf : decide (cell.maxErrLsb ≤ deltaLsb) = false := decide_eq_false (by omega)
      simp [hdf]
    · simp [hexc]
    · have hne : (cell.certEpoch != s9.currentEpoch) = true := bne_iff_ne.mpr hepoch
      simp [hne]
    · simp [hocc]
    · simp [hlight]
  have heq : evalHoloCell exactRgb s9 cell deltaLsb = exactRgb := by
    unfold evalHoloCell
    split
    · rfl
    · simp [hinvalid]
  exact ⟨heq, by rw [heq], by rw [heq, rgbLInfDist_self]⟩

/-- **Theorem 5 (`holo_sensor_path_always_exact`)**:
    Agent sensor mode (`deltaLsb = 0`) ALWAYS returns `exactRgb` bit-for-bit regardless
    of any human holographic approximation certificate. -/
theorem holo_sensor_path_always_exact (exactRgb : List UInt8) (s9 : S9DepState)
    (cell : HoloCellCert) :
    evalHoloCell exactRgb s9 cell 0 = exactRgb := rfl

/-! ## 3. S5 Final-Channel Integer Enclosure Rule (`[L, U]` Midpoint Soundness) -/

/-- Canonical S5 display midpoint for a bounded integer enclosure `[lo, hi] ⊆ [0, 255]`. -/
def s5CanonicalMidpoint (lo hi : Nat) : Nat :=
  (lo + hi) / 2

/-- **Theorem 6 (`s5_enclosure_midpoint_bound`)**:
    From S5 (§S5): if exact final RGB channel `r` lies inside integer enclosure `[lo, hi] ⊆ [0, 255]`
    and `hi - lo ≤ 2 * eps`, then the canonical midpoint `m = (lo + hi) / 2` satisfies
    `m ≤ 255` and `|m - r| ≤ eps`! -/
theorem s5_enclosure_midpoint_bound (lo hi r eps : Nat)
    (hlo : lo ≤ r) (hhi : r ≤ hi) (hmax : hi ≤ 255) (hwidth : hi - lo ≤ 2 * eps) :
    let m := s5CanonicalMidpoint lo hi
    m ≤ 255 ∧ Int.natAbs ((m : Int) - (r : Int)) ≤ eps := by
  unfold s5CanonicalMidpoint
  omega

/-! ## 4. Paired `ObservePipe` Read-Only Noninterference Connection -/

/-- **Theorem 7 (`holo_observePipe_readOnly_and_bounded`)**:
    Pairing a checked `ScanoutCert` with a checked `OpticalMeraCert` preserves canonical
    state `m'.state = m.state` and `stateHash m' = stateHash m` (via `WrelaIR.ParObserve`),
    respects the `≤ 16,384 B` SRAM budget, and bounds holographic RGB error to `≤ 2` LSBs. -/
theorem holo_observePipe_readOnly_and_bounded
    (p : ParProg) (m m' : Mem) (h' : BitVec 64)
    (target : ObserveTarget) (sc : ScanoutCert) (mc : OpticalMeraCert)
    (hsc : checkScanoutCert p target sc = true)
    (hmc : checkOpticalMeraCert mc = true)
    (hev : evalParIR p m = some (m', h'))
    (s9 : S9DepState) (cell : HoloCellCert) :
    m'.state = m.state ∧
    h' = stateHash m ∧
    mc.workgroupSramBytes ≤ MAX_HOLO_SRAM_BYTES ∧
    let exactRgb := (evalObserveWithSdf (resolveObserveSdf p.prog target.shapeName)
      target.pose target.width target.height 0).rgb
    rgbLInfDist (evalHoloCell exactRgb s9 cell mc.deltaLsb) exactRgb ≤ MAX_HOLO_DELTA_LSB := by
  have hro := observePipe_readOnly_stateHash p m m' h' target sc hsc hev
  have hv := optical_sram_and_core_bounds_sound mc hmc
  have hb := holo_certified_2lsb_bound mc hmc
    (evalObserveWithSdf (resolveObserveSdf p.prog target.shapeName)
      target.pose target.width target.height 0).rgb s9 cell
  exact ⟨hro.1, hro.2, hv.2.2.2.1, hb⟩

/-! ## 5. Complete Resource Accounting Conservation (Bytes & Exact Fallback Work) -/

/-- Complete optical resource ledger accounting for ALL asset bytes (cores, indices, LUTs,
    residuals, certificates) AND ALL runtime work (both fast-path AND exact fallback). -/
structure OpticalResourceLedger where
  coreBytes : Nat
  indexBytes : Nat
  lutBytes : Nat
  residualBytes : Nat
  certBytes : Nat
  fastPathWork : Nat
  fallbackWork : Nat
  byteBudget : Nat
  workBudget : Nat
  deriving Repr, DecidableEq, BEq, Inhabited

/-- Total accounted asset bytes (every component included; zero hidden buffers). -/
def totalAssetBytes (l : OpticalResourceLedger) : Nat :=
  l.coreBytes + l.indexBytes + l.lutBytes + l.residualBytes + l.certBytes

/-- Total accounted runtime work (both fast-path AND exact fallback charged explicitly). -/
def totalFrameWork (l : OpticalResourceLedger) : Nat :=
  l.fastPathWork + l.fallbackWork

/-- Per-cell work charge record: whether exact fallback executed, plus fast/fallback cost. -/
structure CellWorkCharge where
  usedFallback : Bool
  fastCost : Nat
  fallbackCost : Nat
  deriving Repr, DecidableEq, BEq, Inhabited

/-- Charge one evaluated cell to `OpticalResourceLedger` (always charges guard/fast cost,
    and additionally charges `fallbackCost` whenever exact fallback ran!). -/
def chargeOneCell (l : OpticalResourceLedger) (ch : CellWorkCharge) : OpticalResourceLedger :=
  { l with
    fastPathWork := l.fastPathWork + ch.fastCost
    fallbackWork := l.fallbackWork + (if ch.usedFallback then ch.fallbackCost else 0) }

/-- Charge a full list of evaluated cells. -/
def chargeCells (l : OpticalResourceLedger) (cs : List CellWorkCharge) : OpticalResourceLedger :=
  cs.foldl chargeOneCell l

def sumFastCharges (cs : List CellWorkCharge) : Nat :=
  (cs.map (fun c => c.fastCost)).sum

def sumFallbackCharges (cs : List CellWorkCharge) : Nat :=
  (cs.map (fun c => if c.usedFallback then c.fallbackCost else 0)).sum

private theorem chargeCells_cons (l : OpticalResourceLedger) (c : CellWorkCharge)
    (rest : List CellWorkCharge) :
    chargeCells l (c :: rest) = chargeCells (chargeOneCell l c) rest := rfl

private theorem sumFastCharges_cons (c : CellWorkCharge) (rest : List CellWorkCharge) :
    sumFastCharges (c :: rest) = c.fastCost + sumFastCharges rest := rfl

private theorem sumFallbackCharges_cons (c : CellWorkCharge) (rest : List CellWorkCharge) :
    sumFallbackCharges (c :: rest) =
      (if c.usedFallback then c.fallbackCost else 0) + sumFallbackCharges rest := rfl

/-- **Theorem 8 (`optical_resource_accounting_conserved`)**:
    Charging any finite list of fast-path and exact-fallback cells preserves `totalAssetBytes`
    and satisfies exact additive conservation on `fastPathWork`, `fallbackWork`, and
    `totalFrameWork` (zero uncharged fallback or guard work). -/
theorem optical_resource_accounting_conserved (l : OpticalResourceLedger)
    (cs : List CellWorkCharge) :
    let l' := chargeCells l cs
    totalAssetBytes l' = totalAssetBytes l ∧
    l'.fastPathWork = l.fastPathWork + sumFastCharges cs ∧
    l'.fallbackWork = l.fallbackWork + sumFallbackCharges cs ∧
    totalFrameWork l' = totalFrameWork l + sumFastCharges cs + sumFallbackCharges cs := by
  induction cs generalizing l with
  | nil =>
    simp [chargeCells, sumFastCharges, sumFallbackCharges, totalFrameWork]
  | cons c rest ih =>
    dsimp only
    rw [chargeCells_cons, sumFastCharges_cons, sumFallbackCharges_cons]
    rcases ih (chargeOneCell l c) with ⟨h1, h2, h3, h4⟩
    have hasset : totalAssetBytes (chargeOneCell l c) = totalAssetBytes l := rfl
    have hfast : (chargeOneCell l c).fastPathWork = l.fastPathWork + c.fastCost := rfl
    have hfall : (chargeOneCell l c).fallbackWork =
        l.fallbackWork + (if c.usedFallback then c.fallbackCost else 0) := rfl
    have htot : totalFrameWork (chargeOneCell l c) =
        totalFrameWork l + c.fastCost + (if c.usedFallback then c.fallbackCost else 0) := by
      unfold totalFrameWork chargeOneCell
      dsimp only
      omega
    refine ⟨h1.trans hasset, ?_, ?_, ?_⟩
    · rw [h2, hfast]; omega
    · rw [h3, hfall]; omega
    · rw [h4, htot]; omega

private theorem chargeCells_budgets (l : OpticalResourceLedger) (cs : List CellWorkCharge) :
    (chargeCells l cs).byteBudget = l.byteBudget ∧
    (chargeCells l cs).workBudget = l.workBudget := by
  induction cs generalizing l with
  | nil => exact ⟨rfl, rfl⟩
  | cons c rest ih =>
    simp only [chargeCells, List.foldl_cons]
    exact ih (chargeOneCell l c)

/-- Check that both total asset bytes and post-frame total work fit declared budgets. -/
def checkOpticalResourceBudget (l : OpticalResourceLedger) (cs : List CellWorkCharge) : Bool :=
  let l' := chargeCells l cs
  decide (totalAssetBytes l' ≤ l'.byteBudget) && decide (totalFrameWork l' ≤ l'.workBudget)

theorem checkOpticalResourceBudget_sound (l : OpticalResourceLedger) (cs : List CellWorkCharge)
    (hok : checkOpticalResourceBudget l cs = true) :
    totalAssetBytes l ≤ l.byteBudget ∧
    totalFrameWork l + sumFastCharges cs + sumFallbackCharges cs ≤ l.workBudget := by
  unfold checkOpticalResourceBudget at hok
  simp only [Bool.and_eq_true, decide_eq_true_eq] at hok
  have hcons := optical_resource_accounting_conserved l cs
  have hbud := chargeCells_budgets l cs
  rw [hcons.1, hcons.2.2.2, hbud.1, hbud.2] at hok
  exact hok

/-! ## 6. Unified `CertChecker` Instance for `OpticalMeraCert` -/

instance : CertGoal OpticalMeraCert where
  Valid := ValidOpticalMeraCert

instance : CertChecker OpticalMeraCert Unit where
  check c _ := checkOpticalMeraCert c
  sound c _ h := optical_sram_and_core_bounds_sound c h

/-! ## 7. Inhabited Positive Witnesses & Concrete Negative Counterexamples -/

def witnessTTCore (idx rL rR : Nat) : OpticalTTCore :=
  { modeIdx := idx, rankLeft := rL, bins := 32, rankRight := rR, qShift := 7,
    weights := [-128, -32, 0, 32, 127] }

def witnessValidMeraCert : OpticalMeraCert :=
  { level := 1
    cores :=
      [ witnessTTCore 0 1 8, witnessTTCore 1 8 8, witnessTTCore 2 8 8,
        witnessTTCore 3 8 8, witnessTTCore 4 8 8, witnessTTCore 5 8 1 ]
    workgroupSramBytes := 9776
    packedDotsPerRay := 80
    deltaLsb := 2
    coreBytes := 10496
    indexBytes := 512
    lutBytes := 256
    residualBytes := 1024
    certBytes := 128 }

def witnessExactRgb : List UInt8 := [100, 150, 200, 64, 128, 250]
def witnessGoodApproxRgb : List UInt8 := [102, 149, 201, 63, 130, 248]
def witnessCorruptApproxRgb : List UInt8 := [255, 0, 0, 0, 255, 0]

def witnessResourceLedger : OpticalResourceLedger :=
  { coreBytes := 10496, indexBytes := 512, lutBytes := 256,
    residualBytes := 1024, certBytes := 128,
    fastPathWork := 0, fallbackWork := 0,
    byteBudget := 16384, workBudget := 1000 }

def witnessCellCharges : List CellWorkCharge :=
  [ ⟨false, 80, 320⟩, ⟨true, 80, 320⟩, ⟨false, 80, 320⟩ ]

/-- Positive witness exercising `checkOpticalMeraCert`, bounded `L∞ ≤ 2` fast-path,
    S5 midpoint `[100, 104] → 102`, exact fallback on S9 invalidation & excursion,
    exact agent sensor path, and conserved resource accounting. -/
theorem witness_optical_mera_positive :
    let s9Clean : S9DepState := ⟨7, false, false, false⟩
    let s9Stale : S9DepState := ⟨8, false, false, false⟩
    let s9Excursion : S9DepState := ⟨7, false, false, true⟩
    let goodCell : HoloCellCert := ⟨true, 7, 2, witnessGoodApproxRgb⟩
    let outFast := evalHoloCell witnessExactRgb s9Clean goodCell 2
    let outStale := evalHoloCell witnessExactRgb s9Stale ⟨true, 7, 2, witnessCorruptApproxRgb⟩ 2
    let outExc := evalHoloCell witnessExactRgb s9Excursion ⟨true, 7, 2, witnessCorruptApproxRgb⟩ 2
    let outSensor := evalHoloCell witnessExactRgb s9Clean goodCell 0
    let ledgerEnd := chargeCells witnessResourceLedger witnessCellCharges
    checkOpticalMeraCert witnessValidMeraCert = true ∧
    outFast = witnessGoodApproxRgb ∧
    rgbLInfDist outFast witnessExactRgb = 2 ∧
    outStale = witnessExactRgb ∧
    fnv1a64 outStale = fnv1a64 witnessExactRgb ∧
    outExc = witnessExactRgb ∧
    outSensor = witnessExactRgb ∧
    s5CanonicalMidpoint 100 104 = 102 ∧
    totalAssetBytes ledgerEnd = 12416 ∧
    ledgerEnd.fastPathWork = 240 ∧
    ledgerEnd.fallbackWork = 320 ∧
    totalFrameWork ledgerEnd = 560 ∧
    checkOpticalResourceBudget witnessResourceLedger witnessCellCharges = true := by decide

/-- Buggy resource ledger that fails to charge exact fallback work. -/
def buggyUnchargedFallback (l : OpticalResourceLedger) (cs : List CellWorkCharge) :
    OpticalResourceLedger :=
  { l with fastPathWork := l.fastPathWork + sumFastCharges cs }

/-- **Negative Controls (`neg_optical_mera_controls`)**:
    1. `workgroupSramBytes = 20144` (> 16,384 B, from §5.3) rejected by `checkOpticalMeraCert`.
    2. `deltaLsb = 3` (> 2 LSBs) rejected.
    3. `packedDotsPerRay = 97` (> 96) rejected.
    4. Core weight `128` (and `-129`) outside `i8` rejected.
    5. Stale S9 epoch or moved occluder with corrupted approx NEVER emits corrupted bytes
       (falls back to `witnessExactRgb` bit-for-bit).
    6. Wide S5 enclosure `[100, 105]` at `ε = 2` violates `hi - lo ≤ 2*ε` (`5 > 4`).
    7. Uncharged fallback work strictly undercounts `totalFrameWork`. -/
theorem neg_optical_mera_controls :
    let badCore : OpticalTTCore := { witnessTTCore 0 1 8 with weights := [0, 128] }
    let badNegCore : OpticalTTCore := { witnessTTCore 0 1 8 with weights := [-129] }
    let s9OccMoved : S9DepState := ⟨7, true, false, false⟩
    let corruptCell : HoloCellCert := ⟨true, 7, 2, witnessCorruptApproxRgb⟩
    checkOpticalMeraCert { witnessValidMeraCert with workgroupSramBytes := 20144 } = false ∧
    checkOpticalMeraCert { witnessValidMeraCert with deltaLsb := 3 } = false ∧
    checkOpticalMeraCert { witnessValidMeraCert with packedDotsPerRay := 97 } = false ∧
    checkTTCore badCore = false ∧
    checkTTCore badNegCore = false ∧
    checkOpticalMeraCert { witnessValidMeraCert with cores := badCore :: witnessValidMeraCert.cores.tail } = false ∧
    evalHoloCell witnessExactRgb s9OccMoved corruptCell 2 ≠ witnessCorruptApproxRgb ∧
    evalHoloCell witnessExactRgb s9OccMoved corruptCell 2 = witnessExactRgb ∧
    decide (105 - 100 ≤ 2 * 2) = false ∧
    totalFrameWork (buggyUnchargedFallback witnessResourceLedger witnessCellCharges) <
      totalFrameWork (chargeCells witnessResourceLedger witnessCellCharges) := by decide

end WrelaIR.OpticalMeraCert
