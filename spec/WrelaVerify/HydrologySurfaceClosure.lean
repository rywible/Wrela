/- Phase 40/42 P0 Physical Invariants Closure (`#313` / `#317`):
   1. Lake-at-Rest & Perched-Cliff Free-Surface Geometry refining
      `cartridges/bench_v2/browser_walk.Wrela:892-962, 1303-1316, 1793-1803`:
      - Exact integer `bilerpQ10` and wet-support weighted free-surface head `wetHeadQ10`.
      - General lake-at-rest theorem: when all wet corners satisfy `g_i + w_i ≤ H` and
        same-bed elevation satisfies `bed ≥ H`, `max(0, H_wet - bed) = 0` (dry uphill
        corners NEVER lift water elevation above `H`).
      - Exact `bb2b60a0` static-ramp closure (`g=(0,512,0,512), w=(64,0,64,0), u=512, ∀ v ∈ [0,1024]`):
        `waterAboveClipped = 0` and `waterAboveGuarded = 0`.
      - Perched-wet-terrace-over-dry-cliff guard (`g_dry < g_wet` bounded by `bed + thinSpill`):
        prevents mid-air floating horizontal sheets while leaving interior 4-wet cells unclipped.
      - Same-coordinate alignment preventing meander-warp uphill climb.
      - Sharp negative controls exhibiting (a) separate `ground + stock` / tapered `(stock*2)/3` /
        warped-bed mismatch uphill climb (`depth = 21, elev = 277 > 64` and `depth = 32, elev = 288 > 64`),
        and (b) unguarded perched-cliff floating sheet (`depth = 320, elev = 576` above `bed = 256`).
   2. Conservative Bounded Fractional Dilute-Sediment Carry refining
      `cartridges/bench_v2/phase40_watershed.Wrela:291-356` and `WrelaVerify.RegionExchange`:
      - Deterministic Euclidean fractional carry accumulator (`diluteEmit`, `diluteNextRes`)
        refining `RegionExchange.due` / `RegionExchange.residue` with bounded residue `res < water`.
      - Exact conservative 4-edge rotating-priority outflow split (`multiEdgeDiluteCarry`) proving
        `outN + outE + outS + outW = emitTot ≤ load` (ZERO double-spending) and
        `q_i = 0 → out_i = 0` (ZERO phantom sediment along dry edges).
      - Multi-tick `History.preserve` total-mass conservation (`load + exported = initLoad`).
      - General constructive finite-tick advection theorem defeating dilute-sediment pinning,
        specialized to `bb2b60a0`'s exact counterexample (`load = 1, water = 16, qOut = 2`:
        emits within `≤ 8` ticks, exact tick `8` from `res = 0`).
      - Sharp negative controls proving (a) truncated `floor(1 * 2 / 16) = 0` pins forever (`∀ t`),
        (b) naive independent multi-edge fractional carry double-spends (`1 + 1 = 2 > load = 1`),
        and (c) zero-flux / dry cells emit `0`. -/
import WrelaVerify.RegionExchange
import WrelaVerify.History
import WrelaVerify.HistoryRun

namespace WrelaVerify.HydrologySurfaceClosure

/-! ==========================================================================
    PART 1: Lake-at-Rest & Perched-Cliff Free-Surface Geometry
    Refines `cartridges/bench_v2/browser_walk.Wrela:892-962, 1303-1316, 1793-1803`
    ========================================================================== -/

/-- Exact Q10 bilinear interpolation matching `browser_walk.Wrela:892-896`
    (`((near >> 5) * (1024 - v) + (far >> 5) * v) >> 15`). -/
def bilerpQ10 (h00 h10 h01 h11 u v : Int) : Int :=
  let near := (1024 - u) * h00 + u * h10
  let far  := (1024 - u) * h01 + u * h11
  ((near / 32) * (1024 - v) + (far / 32) * v) / 32768

/-- Four-corner cell bed heights `g0..g3` and committed water depths `w0..w3`. -/
structure CellCorners where
  g0 : Int
  g1 : Int
  g2 : Int
  g3 : Int
  w0 : Int
  w1 : Int
  w2 : Int
  w3 : Int
  deriving Repr, DecidableEq

/-- Corner bilinear weights scaled by `>> 4` (`/ 16`), matching `browser_walk.Wrela:938-941`. -/
def cornerW0 (u v : Int) : Int := ((1024 - u) * (1024 - v)) / 16
def cornerW1 (u v : Int) : Int := (u * (1024 - v)) / 16
def cornerW2 (u v : Int) : Int := ((1024 - u) * v) / 16
def cornerW3 (u v : Int) : Int := (u * v) / 16

private theorem cornerW_nonneg {u v : Int} (hu0 : 0 ≤ u) (hu1 : u ≤ 1024)
    (hv0 : 0 ≤ v) (hv1 : v ≤ 1024) :
    0 ≤ cornerW0 u v ∧ 0 ≤ cornerW1 u v ∧ 0 ≤ cornerW2 u v ∧ 0 ≤ cornerW3 u v := by
  unfold cornerW0 cornerW1 cornerW2 cornerW3
  refine ⟨Int.ediv_nonneg (Int.mul_nonneg (by omega) (by omega)) (by omega),
          Int.ediv_nonneg (Int.mul_nonneg hu0 (by omega)) (by omega),
          Int.ediv_nonneg (Int.mul_nonneg (by omega) hv0) (by omega),
          Int.ediv_nonneg (Int.mul_nonneg hu0 hv0) (by omega)⟩

/-- Total wet-support weight across corners enabled by `m0..m3`. -/
def wetWeightSum (m0 m1 m2 m3 : Bool) (u v : Int) : Int :=
  (if m0 then cornerW0 u v else 0) +
  (if m1 then cornerW1 u v else 0) +
  (if m2 then cornerW2 u v else 0) +
  (if m3 then cornerW3 u v else 0)

/-- Connected-wet free-surface head `H_wet`, weighted strictly over masked-wet corners
    (dry uphill corners contribute zero weight). -/
def wetHeadQ10 (c : CellCorners) (m0 m1 m2 m3 : Bool) (u v : Int) : Int :=
  let wa := if m0 then cornerW0 u v else 0
  let wb := if m1 then cornerW1 u v else 0
  let wc := if m2 then cornerW2 u v else 0
  let wd := if m3 then cornerW3 u v else 0
  let denom := wa + wb + wc + wd
  if denom ≤ 0 then 0
  else (wa * (c.g0 + c.w0) + wb * (c.g1 + c.w1) + wc * (c.g2 + c.w2) + wd * (c.g3 + c.w3)) / denom

/-- Same-bed clipped free-surface water depth `max(0, H_wet - bed)`. -/
def waterAboveClipped (c : CellCorners) (m0 m1 m2 m3 : Bool) (u v : Int) : Int :=
  if wetWeightSum m0 m1 m2 m3 u v ≤ 0 then 0
  else
    let bed := bilerpQ10 c.g0 c.g1 c.g2 c.g3 u v
    let hWet := wetHeadQ10 c m0 m1 m2 m3 u v
    max 0 (hWet - bed)

/-- Predicate detecting a perched wet terrace overhanging a lower dry cliff (`g_dry < g_wet`). -/
def hasLowerDryCliff (c : CellCorners) (m0 m1 m2 m3 : Bool) : Bool :=
  let wetOverDry := fun (mi mj : Bool) (gi gj : Int) => mi && !mj && decide (gj < gi)
  wetOverDry m0 m1 c.g0 c.g1 || wetOverDry m0 m2 c.g0 c.g2 || wetOverDry m0 m3 c.g0 c.g3 ||
  wetOverDry m1 m0 c.g1 c.g0 || wetOverDry m1 m2 c.g1 c.g2 || wetOverDry m1 m3 c.g1 c.g3 ||
  wetOverDry m2 m0 c.g2 c.g0 || wetOverDry m2 m1 c.g2 c.g1 || wetOverDry m2 m3 c.g2 c.g3 ||
  wetOverDry m3 m0 c.g3 c.g0 || wetOverDry m3 m1 c.g3 c.g1 || wetOverDry m3 m2 c.g3 c.g2

/-- Perched-cliff guarded free-surface depth: clips `H_wet - bed` against the exact same bed
    and caps spillover over a lower dry cliff (`g_dry < g_wet`) by `thinSpill`, preventing
    mid-air floating horizontal water sheets while leaving interior wet cells unclipped. -/
def waterAboveGuarded (c : CellCorners) (m0 m1 m2 m3 : Bool) (u v thinSpill : Int) : Int :=
  let raw := waterAboveClipped c m0 m1 m2 m3 u v
  if hasLowerDryCliff c m0 m1 m2 m3 then min raw (max 0 thinSpill) else raw

/-- Exact `bb2b60a0` static ramp counterexample cell (`g=(0,512,0,512), w=(64,0,64,0)`). -/
def staticRampCell : CellCorners :=
  { g0 := 0, g1 := 512, g2 := 0, g3 := 512, w0 := 64, w1 := 0, w2 := 64, w3 := 0 }

/-- Perched wet terrace overhanging a lower dry cliff (`g=(512,0,512,0), w=(64,0,64,0)`). -/
def perchedCliffCell : CellCorners :=
  { g0 := 512, g1 := 0, g2 := 512, g3 := 0, w0 := 64, w1 := 0, w2 := 64, w3 := 0 }

/-- Buggy separate `ground + stock` depth (interpolating `w` without subtracting bed rise). -/
def buggySeparateStockDepth (c : CellCorners) (u v : Int) : Int :=
  max 0 (bilerpQ10 c.w0 c.w1 c.w2 c.w3 u v)

/-- Buggy tapered separate-stock depth `(2 * bilerp(w)) / 3` (reproducing `depth = 21`, `elev = 277`). -/
def buggyTaperedStockDepth (c : CellCorners) (u v : Int) : Int :=
  max 0 ((bilerpQ10 c.w0 c.w1 c.w2 c.w3 u v * 2) / 3)

/-- Buggy coordinate-mismatched elevation: bed at unwarped `(u, v)` plus water depth evaluated at
    shifted `(uWarped, vWarped)` (matching `browser_walk.Wrela:1308-1316`). -/
def buggyWarpedMismatchSurface (c : CellCorners) (m0 m1 m2 m3 : Bool)
    (u v uWarped vWarped : Int) : Int :=
  bilerpQ10 c.g0 c.g1 c.g2 c.g3 u v + waterAboveClipped c m0 m1 m2 m3 uWarped vWarped

/-- 1. `bilerpQ10` preserves any constant height `h` exactly with zero rounding drift. -/
theorem bilerpQ10_const (h u v : Int) :
    bilerpQ10 h h h h u v = h := by
  unfold bilerpQ10
  have hlin : (1024 - u) * h + u * h = 1024 * h := by
    rw [Int.sub_mul]
    omega
  have hdiv1 : (1024 * h) / 32 = 32 * h := by
    have : (1024 : Int) * h = (32 * h) * 32 := by omega
    rw [this, Int.mul_ediv_cancel _ (by omega)]
  have hlin2 : (32 * h) * (1024 - v) + (32 * h) * v = (32768 : Int) * h := by
    rw [Int.mul_sub]
    omega
  have hdiv2 : ((32768 : Int) * h) / 32768 = h := by
    rw [Int.mul_comm, Int.mul_ediv_cancel _ (by omega)]
  simp only [hlin, hdiv1, hlin2, hdiv2]

private theorem weighted_sum_le_mul {wa wb wc wd h0 h1 h2 h3 H : Int}
    (hwa : 0 ≤ wa) (hwb : 0 ≤ wb) (hwc : 0 ≤ wc) (hwd : 0 ≤ wd)
    (ha : wa > 0 → h0 ≤ H) (hb : wb > 0 → h1 ≤ H)
    (hc : wc > 0 → h2 ≤ H) (hd : wd > 0 → h3 ≤ H) :
    wa * h0 + wb * h1 + wc * h2 + wd * h3 ≤ (wa + wb + wc + wd) * H := by
  have p0 : wa * h0 ≤ wa * H := by
    by_cases h : wa = 0
    · simp [h]
    · exact Int.mul_le_mul_of_nonneg_left (ha (by omega)) hwa
  have p1 : wb * h1 ≤ wb * H := by
    by_cases h : wb = 0
    · simp [h]
    · exact Int.mul_le_mul_of_nonneg_left (hb (by omega)) hwb
  have p2 : wc * h2 ≤ wc * H := by
    by_cases h : wc = 0
    · simp [h]
    · exact Int.mul_le_mul_of_nonneg_left (hc (by omega)) hwc
  have p3 : wd * h3 ≤ wd * H := by
    by_cases h : wd = 0
    · simp [h]
    · exact Int.mul_le_mul_of_nonneg_left (hd (by omega)) hwd
  have hdist : (wa + wb + wc + wd) * H = wa * H + wb * H + wc * H + wd * H := by
    rw [Int.add_mul, Int.add_mul, Int.add_mul]
  omega

/-- 2. Dry corners never lift `wetHeadQ10`: if every enabled wet corner has head `≤ H`,
    then `wetHeadQ10 ≤ H`. -/
theorem wetHeadQ10_le_max (c : CellCorners) (m0 m1 m2 m3 : Bool) (u v H : Int)
    (hu0 : 0 ≤ u) (hu1 : u ≤ 1024) (hv0 : 0 ≤ v) (hv1 : v ≤ 1024)
    (hpos : 0 < wetWeightSum m0 m1 m2 m3 u v)
    (h0 : m0 = true → c.g0 + c.w0 ≤ H) (h1 : m1 = true → c.g1 + c.w1 ≤ H)
    (h2 : m2 = true → c.g2 + c.w2 ≤ H) (h3 : m3 = true → c.g3 + c.w3 ≤ H) :
    wetHeadQ10 c m0 m1 m2 m3 u v ≤ H := by
  obtain ⟨hw0, hw1, hw2, hw3⟩ := cornerW_nonneg hu0 hu1 hv0 hv1
  unfold wetHeadQ10
  unfold wetWeightSum at hpos
  have hnotle : ¬ ((if m0 then cornerW0 u v else 0) + (if m1 then cornerW1 u v else 0) +
      (if m2 then cornerW2 u v else 0) + (if m3 then cornerW3 u v else 0) ≤ 0) := by omega
  simp only [ite_eq_right hnotle]
  have hwa : 0 ≤ (if m0 then cornerW0 u v else 0) := by cases m0 <;> simp [hw0]
  have hwb : 0 ≤ (if m1 then cornerW1 u v else 0) := by cases m1 <;> simp [hw1]
  have hwc : 0 ≤ (if m2 then cornerW2 u v else 0) := by cases m2 <;> simp [hw2]
  have hwd : 0 ≤ (if m3 then cornerW3 u v else 0) := by cases m3 <;> simp [hw3]
  have hnum := weighted_sum_le_mul (H := H) hwa hwb hwc hwd
    (fun h => by cases hm : m0 with | false => simp [hm] at h | true => exact h0 hm)
    (fun h => by cases hm : m1 with | false => simp [hm] at h | true => exact h1 hm)
    (fun h => by cases hm : m2 with | false => simp [hm] at h | true => exact h2 hm)
    (fun h => by cases hm : m3 with | false => simp [hm] at h | true => exact h3 hm)
  have hdiv := Int.ediv_le_ediv hpos hnum
  rwa [Int.mul_ediv_cancel_left H (by omega)] at hdiv

/-- 3. Exact lake-at-rest head preservation: if every enabled wet corner shares constant
    free-surface elevation `H`, then `wetHeadQ10 = H` identically. -/
theorem wetHeadQ10_eq_const (c : CellCorners) (m0 m1 m2 m3 : Bool) (u v H : Int)
    (hpos : 0 < wetWeightSum m0 m1 m2 m3 u v)
    (h0 : m0 = true → c.g0 + c.w0 = H) (h1 : m1 = true → c.g1 + c.w1 = H)
    (h2 : m2 = true → c.g2 + c.w2 = H) (h3 : m3 = true → c.g3 + c.w3 = H) :
    wetHeadQ10 c m0 m1 m2 m3 u v = H := by
  unfold wetHeadQ10
  unfold wetWeightSum at hpos
  have hnotle : ¬ ((if m0 then cornerW0 u v else 0) + (if m1 then cornerW1 u v else 0) +
      (if m2 then cornerW2 u v else 0) + (if m3 then cornerW3 u v else 0) ≤ 0) := by omega
  simp only [ite_eq_right hnotle]
  have t0 : (if m0 then cornerW0 u v else 0) * (c.g0 + c.w0) =
      (if m0 then cornerW0 u v else 0) * H := by
    cases hm : m0 with | false => simp | true => simp [h0 hm]
  have t1 : (if m1 then cornerW1 u v else 0) * (c.g1 + c.w1) =
      (if m1 then cornerW1 u v else 0) * H := by
    cases hm : m1 with | false => simp | true => simp [h1 hm]
  have t2 : (if m2 then cornerW2 u v else 0) * (c.g2 + c.w2) =
      (if m2 then cornerW2 u v else 0) * H := by
    cases hm : m2 with | false => simp | true => simp [h2 hm]
  have t3 : (if m3 then cornerW3 u v else 0) * (c.g3 + c.w3) =
      (if m3 then cornerW3 u v else 0) * H := by
    cases hm : m3 with | false => simp | true => simp [h3 hm]
  rw [t0, t1, t2, t3]
  have hsum :
      (if m0 then cornerW0 u v else 0) * H + (if m1 then cornerW1 u v else 0) * H +
      (if m2 then cornerW2 u v else 0) * H + (if m3 then cornerW3 u v else 0) * H =
      ((if m0 then cornerW0 u v else 0) + (if m1 then cornerW1 u v else 0) +
       (if m2 then cornerW2 u v else 0) + (if m3 then cornerW3 u v else 0)) * H := by
    rw [Int.add_mul, Int.add_mul, Int.add_mul]
  rw [hsum, Int.mul_ediv_cancel_left H (by omega)]

/-- 4. General Lake-at-Rest Theorem: wherever the exact same bed rises to or above the
    wet-corner head ceiling `H`, both `waterAboveClipped` and `waterAboveGuarded` vanish. -/
theorem lake_at_rest_dry_uphill_zero (c : CellCorners) (m0 m1 m2 m3 : Bool)
    (u v H thinSpill : Int)
    (hu0 : 0 ≤ u) (hu1 : u ≤ 1024) (hv0 : 0 ≤ v) (hv1 : v ≤ 1024)
    (h0 : m0 = true → c.g0 + c.w0 ≤ H) (h1 : m1 = true → c.g1 + c.w1 ≤ H)
    (h2 : m2 = true → c.g2 + c.w2 ≤ H) (h3 : m3 = true → c.g3 + c.w3 ≤ H)
    (hbed : H ≤ bilerpQ10 c.g0 c.g1 c.g2 c.g3 u v) :
    waterAboveClipped c m0 m1 m2 m3 u v = 0 ∧
    waterAboveGuarded c m0 m1 m2 m3 u v thinSpill = 0 := by
  have hclip : waterAboveClipped c m0 m1 m2 m3 u v = 0 := by
    unfold waterAboveClipped
    by_cases hle : wetWeightSum m0 m1 m2 m3 u v ≤ 0
    · exact ite_eq_left hle
    · rw [ite_eq_right hle]
      have hhead := wetHeadQ10_le_max c m0 m1 m2 m3 u v H hu0 hu1 hv0 hv1 (by omega) h0 h1 h2 h3
      dsimp only
      omega
  refine ⟨hclip, ?_⟩
  unfold waterAboveGuarded
  rw [hclip]
  cases hasLowerDryCliff c m0 m1 m2 m3 <;> simp <;> omega

/-- Helper: exact ramp bed height at `u = 512` for any `v`. -/
private theorem staticRamp_bed_mid (v : Int) :
    bilerpQ10 0 512 0 512 512 v = 256 := by
  unfold bilerpQ10
  have h1 : ((1024 - (512 : Int)) * 0 + 512 * 512) / 32 = 8192 := by decide
  have h2 : (8192 : Int) * (1024 - v) + 8192 * v = 8388608 := by
    rw [Int.mul_sub]
    omega
  simp only [h1, h2]
  decide

/-- Helper: exact ramp bilinear stock at `u = 512` for any `v`. -/
private theorem staticRamp_stock_mid (v : Int) :
    bilerpQ10 64 0 64 0 512 v = 32 := by
  unfold bilerpQ10
  have h1 : ((1024 - (512 : Int)) * 64 + 512 * 0) / 32 = 1024 := by decide
  have h2 : (1024 : Int) * (1024 - v) + 1024 * v = 1048576 := by
    rw [Int.mul_sub]
    omega
  simp only [h1, h2]
  decide

/-- 5. Exact `bb2b60a0` Static-Ramp Closure (`#313` / `#317`):
    On `g=(0,512,0,512), w=(64,0,64,0), u=512`, for EVERY `v ∈ [0, 1024]`,
    bed height is `256` and both `waterAboveClipped` and `waterAboveGuarded` are identically `0`. -/
theorem static_ramp_lake_at_rest_zero (v thinSpill : Int) (hv0 : 0 ≤ v) (hv1 : v ≤ 1024) :
    bilerpQ10 staticRampCell.g0 staticRampCell.g1 staticRampCell.g2 staticRampCell.g3 512 v = 256 ∧
    waterAboveClipped staticRampCell true false true false 512 v = 0 ∧
    waterAboveGuarded staticRampCell true false true false 512 v thinSpill = 0 := by
  have hbed : bilerpQ10 staticRampCell.g0 staticRampCell.g1 staticRampCell.g2 staticRampCell.g3 512 v = 256 :=
    staticRamp_bed_mid v
  obtain ⟨hc, hg⟩ := lake_at_rest_dry_uphill_zero staticRampCell true false true false 512 v 64 thinSpill
    (by omega) (by omega) hv0 hv1
    (fun _ => by decide) (fun h => by cases h) (fun _ => by decide) (fun h => by cases h)
    (by omega)
  exact ⟨hbed, hc, hg⟩

/-- 6. Perched-Terrace-Over-Dry-Cliff Guard Theorem (`#313` / `#317`):
    Whenever a wet terrace sits above a lower dry cliff (`hasLowerDryCliff = true`) and
    `0 ≤ thinSpill`, `waterAboveGuarded` is non-negative and bounded by `thinSpill`, so the
    rendered surface stays within `bed + thinSpill` (preventing floating mid-air sheets). -/
theorem perched_cliff_guard_bounds_overhang (c : CellCorners) (m0 m1 m2 m3 : Bool)
    (u v thinSpill : Int) (hcliff : hasLowerDryCliff c m0 m1 m2 m3 = true) (hth : 0 ≤ thinSpill) :
    0 ≤ waterAboveGuarded c m0 m1 m2 m3 u v thinSpill ∧
    waterAboveGuarded c m0 m1 m2 m3 u v thinSpill ≤ thinSpill ∧
    bilerpQ10 c.g0 c.g1 c.g2 c.g3 u v + waterAboveGuarded c m0 m1 m2 m3 u v thinSpill ≤
      bilerpQ10 c.g0 c.g1 c.g2 c.g3 u v + thinSpill := by
  unfold waterAboveGuarded
  rw [hcliff]
  have hraw : 0 ≤ waterAboveClipped c m0 m1 m2 m3 u v := by
    unfold waterAboveClipped
    split
    · omega
    · dsimp only; omega
  simp only [↓reduceIte]
  omega

/-- 7. Interior Open-Water Preservation: when all 4 corners are wet, `hasLowerDryCliff = false`
    and `waterAboveGuarded` equals exact `waterAboveClipped` (zero artificial clamping). -/
theorem interior_wet_unclipped_exact (c : CellCorners) (u v thinSpill : Int) :
    hasLowerDryCliff c true true true true = false ∧
    waterAboveGuarded c true true true true u v thinSpill =
      waterAboveClipped c true true true true u v := by
  have hfalse : hasLowerDryCliff c true true true true = false := by
    unfold hasLowerDryCliff
    simp
  refine ⟨hfalse, ?_⟩
  unfold waterAboveGuarded
  rw [hfalse]
  simp

/-- 8. Same-Coordinate Free-Surface Ceiling: when bed and depth are evaluated at the SAME
    coordinates `(u, v)`, the resulting free surface never exceeds `max(bed(u,v), H)`. -/
theorem same_bed_coord_prevents_meander_climb (c : CellCorners) (m0 m1 m2 m3 : Bool)
    (u v H thinSpill : Int)
    (hu0 : 0 ≤ u) (hu1 : u ≤ 1024) (hv0 : 0 ≤ v) (hv1 : v ≤ 1024)
    (h0 : m0 = true → c.g0 + c.w0 ≤ H) (h1 : m1 = true → c.g1 + c.w1 ≤ H)
    (h2 : m2 = true → c.g2 + c.w2 ≤ H) (h3 : m3 = true → c.g3 + c.w3 ≤ H) :
    let bed := bilerpQ10 c.g0 c.g1 c.g2 c.g3 u v
    bed + waterAboveClipped c m0 m1 m2 m3 u v ≤ max bed H ∧
    bed + waterAboveGuarded c m0 m1 m2 m3 u v thinSpill ≤ max bed H := by
  intro bed
  have hclip_le : bed + waterAboveClipped c m0 m1 m2 m3 u v ≤ max bed H := by
    unfold waterAboveClipped
    by_cases hle : wetWeightSum m0 m1 m2 m3 u v ≤ 0
    · rw [ite_eq_left hle]; omega
    · rw [ite_eq_right hle]
      have hh := wetHeadQ10_le_max c m0 m1 m2 m3 u v H hu0 hu1 hv0 hv1 (by omega) h0 h1 h2 h3
      dsimp only
      change bed + max 0 (wetHeadQ10 c m0 m1 m2 m3 u v - bed) ≤ max bed H
      omega
  have hguard_le : waterAboveGuarded c m0 m1 m2 m3 u v thinSpill ≤
      waterAboveClipped c m0 m1 m2 m3 u v := by
    unfold waterAboveGuarded
    cases hasLowerDryCliff c m0 m1 m2 m3 <;> simp <;> omega
  exact ⟨hclip_le, by omega⟩

/-- 9. Sharp Negative Control (`bb2b60a0` `#313` / `#317`):
    On `staticRampCell` (`g=(0,512,0,512), w=(64,0,64,0), u=512`, ANY `v : Int`):
    - Separate `ground + stock` produces `depth = 32` at `elev = 288 > 64`;
    - Tapered separate `ground + (stock * 2)/3` produces `depth = 21` at `elev = 277 > 64`;
    - Warped-bed mismatch (`u = 512`, `uWarped = 86`, `v = 512`) also produces `depth = 21`
      at `elev = 277 > 64` (above the ONLY wet head `64`!). -/
theorem neg_separate_ground_stock_ramp_uphill_climb (v : Int) :
    let bed := bilerpQ10 staticRampCell.g0 staticRampCell.g1 staticRampCell.g2 staticRampCell.g3 512 v
    buggySeparateStockDepth staticRampCell 512 v = 32 ∧
    bed + buggySeparateStockDepth staticRampCell 512 v = 288 ∧
    buggyTaperedStockDepth staticRampCell 512 v = 21 ∧
    bed + buggyTaperedStockDepth staticRampCell 512 v = 277 ∧
    waterAboveClipped staticRampCell true false true false 86 512 = 21 ∧
    buggyWarpedMismatchSurface staticRampCell true false true false 512 512 86 512 = 277 := by
  have hbed := staticRamp_bed_mid v
  have hst := staticRamp_stock_mid v
  have hsep : buggySeparateStockDepth staticRampCell 512 v = 32 := by
    unfold buggySeparateStockDepth
    change max 0 (bilerpQ10 64 0 64 0 512 v) = 32
    rw [hst]
    decide
  have htap : buggyTaperedStockDepth staticRampCell 512 v = 21 := by
    unfold buggyTaperedStockDepth
    change max 0 ((bilerpQ10 64 0 64 0 512 v * 2) / 3) = 21
    rw [hst]
    decide
  have hwarp : waterAboveClipped staticRampCell true false true false 86 512 = 21 := by decide
  have hmism : buggyWarpedMismatchSurface staticRampCell true false true false 512 512 86 512 = 277 := by
    decide
  refine ⟨hsep, ?_, htap, ?_, hwarp, hmism⟩
  · change bilerpQ10 0 512 0 512 512 v + buggySeparateStockDepth staticRampCell 512 v = 288
    omega
  · change bilerpQ10 0 512 0 512 512 v + buggyTaperedStockDepth staticRampCell 512 v = 277
    omega

/-- 10. Sharp Negative Control (Perched Terrace Floating Sheet):
    On `perchedCliffCell` (`g=(512,0,512,0), w=(64,0,64,0)` at `u=512, v=512`), unguarded
    `waterAboveClipped` produces a `320`-unit-thick mid-air sheet (`elev = 576` above `bed = 256`),
    whereas `waterAboveGuarded` with `thinSpill = 2` caps overhang cleanly to `2` (`elev = 258`). -/
theorem neg_perched_cliff_unguarded_floating_sheet :
    hasLowerDryCliff perchedCliffCell true false true false = true ∧
    bilerpQ10 perchedCliffCell.g0 perchedCliffCell.g1 perchedCliffCell.g2 perchedCliffCell.g3 512 512 = 256 ∧
    waterAboveClipped perchedCliffCell true false true false 512 512 = 320 ∧
    waterAboveGuarded perchedCliffCell true false true false 512 512 2 = 2 := by
  decide

/-! ==========================================================================
    PART 2: Conservative Bounded Fractional Dilute-Sediment Carry
    Refines `cartridges/bench_v2/phase40_watershed.Wrela:291-356` & `RegionExchange`
    ========================================================================== -/

/-- Conservative fractional dilute-sediment emission matching `RegionExchange.due`. -/
def diluteEmit (load res qOut water : Nat) : Nat :=
  if water == 0 || load == 0 || qOut == 0 then 0
  else (load * qOut + res) / water

/-- Next fractional residue accumulator matching `RegionExchange.residue` (resetting to `0`
    when dry or empty, and clamping `< water` across zero-flux pauses). -/
def diluteNextRes (load res qOut water : Nat) : Nat :=
  if water == 0 || load == 0 then 0
  else if qOut == 0 then min res (water - 1)
  else (load * qOut + res) % water

/-- Rotating-priority 4-edge remainder assignment strictly targeting edges with `q_i > 0`. -/
def assignRemainder4 (qN qE qS qW rem : Nat) (phase : Fin 4) : Nat × Nat × Nat × Nat :=
  let pick := fun (k : Nat) =>
    match k % 4 with
    | 0 => qN != 0
    | 1 => qE != 0
    | 2 => qS != 0
    | _ => qW != 0
  let target : Nat :=
    if pick phase.val then phase.val % 4
    else if pick (phase.val + 1) then (phase.val + 1) % 4
    else if pick (phase.val + 2) then (phase.val + 2) % 4
    else (phase.val + 3) % 4
  match target with
  | 0 => (rem, 0, 0, 0)
  | 1 => (0, rem, 0, 0)
  | 2 => (0, 0, rem, 0)
  | _ => (0, 0, 0, rem)

/-- Distribute a known total quantum `emitTot` conservatively across 4 edges `(qN, qE, qS, qW)`. -/
def split4Edges (emitTot qN qE qS qW : Nat) (phase : Fin 4) : Nat × Nat × Nat × Nat :=
  let qTot := qN + qE + qS + qW
  if qTot == 0 || emitTot == 0 then (0, 0, 0, 0)
  else
    let eN := min emitTot ((emitTot * qN) / qTot)
    let r1 := emitTot - eN
    let eE := min r1 ((emitTot * qE) / qTot)
    let r2 := r1 - eE
    let eS := min r2 ((emitTot * qS) / qTot)
    let r3 := r2 - eS
    let eW := min r3 ((emitTot * qW) / qTot)
    let rem := r3 - eW
    let (aN, aE, aS, aW) := assignRemainder4 qN qE qS qW rem phase
    (eN + aN, eE + aE, eS + aS, eW + aW)

/-- Exact conservative 4-edge dilute-sediment advection (`N, E, S, W` outputs + next residue). -/
def multiEdgeDiluteCarry (load res qN qE qS qW water : Nat) (phase : Fin 4) :
    (Nat × Nat × Nat × Nat) × Nat :=
  let qTot := qN + qE + qS + qW
  let emitTot := diluteEmit load res qTot water
  let nextRes := diluteNextRes load res qTot water
  (split4Edges emitTot qN qE qS qW phase, nextRes)

/-- 11. Core Single-Edge Conservation & Bounded-Residue Invariant:
    Under `res < water` and `qOut ≤ water`, emission never exceeds `load`, residue stays
    strictly `< water`, and the Euclidean balance equation holds identically. -/
theorem diluteEmit_le_load_and_res_lt {load res qOut water : Nat}
    (hres : res < water) (hcfl : qOut ≤ water) :
    diluteEmit load res qOut water ≤ load ∧
    diluteNextRes load res qOut water < water ∧
    (0 < load → 0 < qOut →
      water * diluteEmit load res qOut water + diluteNextRes load res qOut water =
        load * qOut + res) := by
  have hwpos : 0 < water := by omega
  have hwne : (water == 0) = false := by cases water with | zero => omega | succ _ => rfl
  by_cases hload : load = 0
  · subst hload
    unfold diluteEmit diluteNextRes
    simp [hwpos]
  · have hlne : (load == 0) = false := by cases load with | zero => exact absurd rfl hload | succ _ => rfl
    by_cases hq : qOut = 0
    · subst hq
      unfold diluteEmit diluteNextRes
      simp only [hwne, hlne, Bool.false_or, beq_self_eq_true, Bool.or_true, Bool.false_eq_true, ↓reduceIte]
      exact ⟨Nat.zero_le _, by omega, fun _ h => by omega⟩
    · have hqne : (qOut == 0) = false := by cases qOut with | zero => exact absurd rfl hq | succ _ => rfl
      unfold diluteEmit diluteNextRes
      simp only [hwne, hlne, hqne, Bool.false_or, Bool.false_eq_true, ↓reduceIte]
      have hmul : load * qOut ≤ load * water := Nat.mul_le_mul_left load hcfl
      have hle : (load * qOut + res) / water ≤ load := by
        apply (Nat.div_le_iff_le_mul hwpos).mpr
        omega
      exact ⟨hle, Nat.mod_lt _ hwpos, fun _ _ => Nat.div_add_mod _ _⟩

/-- 12. Direct Refinement of `WrelaVerify.RegionExchange`:
    When `0 < load`, `0 < qOut`, and `res < water`, `diluteEmit` and `diluteNextRes`
    equal `RegionExchange.due` and `RegionExchange.residue` identically. -/
theorem dilute_carry_matches_regionExchange {load res qOut water : Nat}
    (hload : 0 < load) (hq : 0 < qOut) (hres : res < water) :
    diluteEmit load res qOut water = WrelaVerify.RegionExchange.due load res qOut water ∧
    diluteNextRes load res qOut water = WrelaVerify.RegionExchange.residue load res qOut water := by
  have hwne : (water == 0) = false := by cases water with | zero => omega | succ _ => rfl
  have hlne : (load == 0) = false := by cases load with | zero => omega | succ _ => rfl
  have hqne : (qOut == 0) = false := by cases qOut with | zero => omega | succ _ => rfl
  unfold diluteEmit diluteNextRes WrelaVerify.RegionExchange.due WrelaVerify.RegionExchange.residue
  simp only [hwne, hlne, hqne, Bool.false_or, Bool.false_eq_true, ↓reduceIte, ite_eq_left hload]
  trivial

private theorem assignRemainder4_sum (qN qE qS qW rem : Nat) (phase : Fin 4) :
    let r := assignRemainder4 qN qE qS qW rem phase
    r.1 + r.2.1 + r.2.2.1 + r.2.2.2 = rem := by
  unfold assignRemainder4
  dsimp only
  split <;> simp

private theorem assignRemainder4_respects_zero {qN qE qS qW : Nat} (rem : Nat) (phase : Fin 4)
    (hpos : 0 < qN + qE + qS + qW) :
    let r := assignRemainder4 qN qE qS qW rem phase
    (qN = 0 → r.1 = 0) ∧ (qE = 0 → r.2.1 = 0) ∧
    (qS = 0 → r.2.2.1 = 0) ∧ (qW = 0 → r.2.2.2 = 0) := by
  rcases phase with ⟨p, hp⟩
  have hp4 : p = 0 ∨ p = 1 ∨ p = 2 ∨ p = 3 := by omega
  unfold assignRemainder4
  dsimp only
  rcases hp4 with rfl | rfl | rfl | rfl
  all_goals
    cases hN : (qN != 0) <;> cases hE : (qE != 0) <;> cases hS : (qS != 0) <;> cases hW : (qW != 0)
    all_goals simp_all <;> omega

private theorem split4Edges_sum {emitTot qN qE qS qW : Nat} (phase : Fin 4)
    (hzero : qN + qE + qS + qW = 0 → emitTot = 0) :
    let s := split4Edges emitTot qN qE qS qW phase
    s.1 + s.2.1 + s.2.2.1 + s.2.2.2 = emitTot := by
  unfold split4Edges
  dsimp only
  by_cases hq : qN + qE + qS + qW = 0
  · have he := hzero hq
    simp [hq, he]
  · by_cases he : emitTot = 0
    · simp [he]
    · have hqf : ((qN + qE + qS + qW) == 0) = false := by
        cases h : qN + qE + qS + qW with | zero => exact absurd h hq | succ _ => rfl
      have hef : (emitTot == 0) = false := by
        cases h : emitTot with | zero => exact absurd h he | succ _ => rfl
      simp only [hqf, hef, Bool.false_or, Bool.false_eq_true, ↓reduceIte]
      let eN := min emitTot ((emitTot * qN) / (qN + qE + qS + qW))
      let r1 := emitTot - eN
      let eE := min r1 ((emitTot * qE) / (qN + qE + qS + qW))
      let r2 := r1 - eE
      let eS := min r2 ((emitTot * qS) / (qN + qE + qS + qW))
      let r3 := r2 - eS
      let eW := min r3 ((emitTot * qW) / (qN + qE + qS + qW))
      let rem := r3 - eW
      have hrem := assignRemainder4_sum qN qE qS qW rem phase
      dsimp only at hrem
      change (eN + (assignRemainder4 qN qE qS qW rem phase).1) +
             (eE + (assignRemainder4 qN qE qS qW rem phase).2.1) +
             (eS + (assignRemainder4 qN qE qS qW rem phase).2.2.1) +
             (eW + (assignRemainder4 qN qE qS qW rem phase).2.2.2) = emitTot
      omega

private theorem split4Edges_zero_flux (emitTot qN qE qS qW : Nat) (phase : Fin 4) :
    let s := split4Edges emitTot qN qE qS qW phase
    (qN = 0 → s.1 = 0) ∧ (qE = 0 → s.2.1 = 0) ∧
    (qS = 0 → s.2.2.1 = 0) ∧ (qW = 0 → s.2.2.2 = 0) := by
  unfold split4Edges
  dsimp only
  by_cases hq : qN + qE + qS + qW = 0
  · simp [hq]
  · by_cases he : emitTot = 0
    · simp [he]
    · have hqf : ((qN + qE + qS + qW) == 0) = false := by
        cases h : qN + qE + qS + qW with | zero => exact absurd h hq | succ _ => rfl
      have hef : (emitTot == 0) = false := by
        cases h : emitTot with | zero => exact absurd h he | succ _ => rfl
      simp only [hqf, hef, Bool.false_or, Bool.false_eq_true, ↓reduceIte]
      have hpos : 0 < qN + qE + qS + qW := by omega
      let eN := min emitTot ((emitTot * qN) / (qN + qE + qS + qW))
      let r1 := emitTot - eN
      let eE := min r1 ((emitTot * qE) / (qN + qE + qS + qW))
      let r2 := r1 - eE
      let eS := min r2 ((emitTot * qS) / (qN + qE + qS + qW))
      let r3 := r2 - eS
      let eW := min r3 ((emitTot * qW) / (qN + qE + qS + qW))
      let rem := r3 - eW
      obtain ⟨hN, hE, hS, hW⟩ := assignRemainder4_respects_zero (qN := qN) (qE := qE)
        (qS := qS) (qW := qW) rem phase hpos
      refine ⟨fun h => ?_, fun h => ?_, fun h => ?_, fun h => ?_⟩
      · have h1 : (assignRemainder4 qN qE qS qW rem phase).1 = 0 := hN h
        have h2 : eN = 0 := by simp [eN, h]
        change eN + (assignRemainder4 qN qE qS qW rem phase).1 = 0
        omega
      · have h1 : (assignRemainder4 qN qE qS qW rem phase).2.1 = 0 := hE h
        have h2 : eE = 0 := by simp [eE, h]
        change eE + (assignRemainder4 qN qE qS qW rem phase).2.1 = 0
        omega
      · have h1 : (assignRemainder4 qN qE qS qW rem phase).2.2.1 = 0 := hS h
        have h2 : eS = 0 := by simp [eS, h]
        change eS + (assignRemainder4 qN qE qS qW rem phase).2.2.1 = 0
        omega
      · have h1 : (assignRemainder4 qN qE qS qW rem phase).2.2.2 = 0 := hW h
        have h2 : eW = 0 := by simp [eW, h]
        change eW + (assignRemainder4 qN qE qS qW rem phase).2.2.2 = 0
        omega

/-- 13. Conservative 4-Edge Multi-Outflow Conservation (ZERO Double-Spending):
    Across arbitrary 4-neighbor outflows `(qN, qE, qS, qW)` with `qN + qE + qS + qW ≤ water`
    and `res < water`, total exported sediment equals `diluteEmit ≤ load`, residue stays `< water`,
    and `(load - totalOut) + totalOut = load`. -/
theorem multiEdgeSplit_exact_conservation {load res qN qE qS qW water : Nat} (phase : Fin 4)
    (hres : res < water) (hcfl : qN + qE + qS + qW ≤ water) :
    let out := multiEdgeDiluteCarry load res qN qE qS qW water phase
    let totalOut := out.1.1 + out.1.2.1 + out.1.2.2.1 + out.1.2.2.2
    totalOut = diluteEmit load res (qN + qE + qS + qW) water ∧
    totalOut ≤ load ∧
    out.2 < water ∧
    (load - totalOut) + totalOut = load := by
  obtain ⟨hle, hlt, _⟩ := diluteEmit_le_load_and_res_lt (load := load) hres hcfl
  have hzero : qN + qE + qS + qW = 0 → diluteEmit load res (qN + qE + qS + qW) water = 0 := by
    intro hq
    unfold diluteEmit
    simp [hq]
  have hsum := split4Edges_sum (emitTot := diluteEmit load res (qN + qE + qS + qW) water)
    (qN := qN) (qE := qE) (qS := qS) (qW := qW) phase hzero
  unfold multiEdgeDiluteCarry
  dsimp only at hsum ⊢
  exact ⟨hsum, by omega, hlt, by omega⟩

/-- 14. Zero-Flux Edge Hygiene: no sediment is ever exported along an edge with `q_i = 0`. -/
theorem multiEdgeSplit_zero_flux_zero_out (load res qN qE qS qW water : Nat) (phase : Fin 4) :
    let out := (multiEdgeDiluteCarry load res qN qE qS qW water phase).1
    (qN = 0 → out.1 = 0) ∧ (qE = 0 → out.2.1 = 0) ∧
    (qS = 0 → out.2.2.1 = 0) ∧ (qW = 0 → out.2.2.2 = 0) := by
  unfold multiEdgeDiluteCarry
  exact split4Edges_zero_flux (diluteEmit load res (qN + qE + qS + qW) water) qN qE qS qW phase

/-- Closed-cell + sink state for multi-tick `History.preserve` conservation lift. -/
structure DiluteCellState where
  load : Nat
  res : Nat
  exported : Nat
  deriving Repr, DecidableEq

/-- One multi-edge carry tick parameterized by `(qN, qE, qS, qW, phase)` with fixed `water > 0`. -/
structure DiluteAction (water : Nat) where
  qN : Nat
  qE : Nat
  qS : Nat
  qW : Nat
  phase : Fin 4
  cfl : qN + qE + qS + qW ≤ water

def diluteCellStep (water : Nat) (s : DiluteCellState) (a : DiluteAction water) :
    DiluteCellState :=
  let out := multiEdgeDiluteCarry s.load s.res a.qN a.qE a.qS a.qW water a.phase
  let totalOut := out.1.1 + out.1.2.1 + out.1.2.2.1 + out.1.2.2.2
  { load := s.load - totalOut, res := out.2, exported := s.exported + totalOut }

/-- 15. Multi-Tick `History.preserve` Conservation Lift:
    Across ANY `History.advance` trace of 4-edge outflows satisfying CFL (`∑ q_i ≤ water`),
    total suspended + exported sediment is conserved identically and `res < water`. -/
theorem dilute_carry_history_conserves_mass {water initLoad initRes : Nat}
    {D F R : Type} (p : WrelaVerify.History.Policy DiluteCellState D F R)
    (cur : WrelaVerify.History.Cursor DiluteCellState D F R)
    (hinit : cur.state.world = { load := initLoad, res := initRes, exported := 0 })
    (hres0 : initRes < water)
    (acts : List (DiluteAction water)) :
    let final := (WrelaVerify.History.advance p (diluteCellStep water) cur acts).state.world
    final.load + final.exported = initLoad ∧ final.res < water := by
  refine WrelaVerify.History.preserve p (diluteCellStep water)
    (fun s => s.load + s.exported = initLoad ∧ s.res < water)
    ?_ cur ?_ acts
  · intro s a ⟨hsum, hres⟩ _
    obtain ⟨_, hle, hlt, hbal⟩ := multiEdgeSplit_exact_conservation (load := s.load) a.phase hres a.cfl
    unfold diluteCellStep
    dsimp only at hle hlt hbal ⊢
    exact ⟨by omega, hlt⟩
  · rw [hinit]
    exact ⟨Nat.add_zero initLoad, hres0⟩

/-- Steady throughflow residue trajectory under constant `(load, qOut, water)` while tracking
    whether at least one quantum has been emitted (`emitted : Bool`). -/
def steadyCarryTrace (load qOut water : Nat) : Nat → Nat → Nat × Bool
  | 0, res => (res, false)
  | k + 1, res =>
    let emit := diluteEmit load res qOut water
    let nextRes := diluteNextRes load res qOut water
    let (finalRes, later) := steadyCarryTrace load qOut water k nextRes
    (finalRes, decide (0 < emit) || later)

private theorem steadyCarryTrace_no_emit_residue {load qOut water : Nat}
    (hload : 0 < load) (hq : 0 < qOut) (hcfl : qOut ≤ water) :
    ∀ k res, res < water → (steadyCarryTrace load qOut water k res).2 = false →
      res + k * (load * qOut) < water ∧
      (steadyCarryTrace load qOut water k res).1 = res + k * (load * qOut) := by
  have hwne : (water == 0) = false := by cases water with | zero => omega | succ _ => rfl
  have hlne : (load == 0) = false := by cases load with | zero => omega | succ _ => rfl
  have hqne : (qOut == 0) = false := by cases qOut with | zero => omega | succ _ => rfl
  intro k
  induction k with
  | zero =>
    intro res hres _
    simp [steadyCarryTrace, hres]
  | succ k ih =>
    intro res hres hno
    unfold steadyCarryTrace at hno ⊢
    dsimp only at hno ⊢
    have hnow : diluteEmit load res qOut water = 0 := by
      cases hdec : decide (0 < diluteEmit load res qOut water) with
      | false =>
        have : ¬ (0 < diluteEmit load res qOut water) := of_decide_eq_false hdec
        omega
      | true => simp [hdec] at hno
    have hlat : (steadyCarryTrace load qOut water k (diluteNextRes load res qOut water)).2 = false := by
      have hdec : decide (0 < diluteEmit load res qOut water) = false := by
        simp [hnow]
      simpa [hdec] using hno
    have hlt_step : load * qOut + res < water := by
      unfold diluteEmit at hnow
      simp only [hwne, hlne, hqne, Bool.false_or, Bool.false_eq_true, ↓reduceIte] at hnow
      have hdiv0 := Nat.div_add_mod (load * qOut + res) water
      rw [hnow, Nat.mul_zero, Nat.zero_add] at hdiv0
      have hmodlt := Nat.mod_lt (load * qOut + res) (by omega : 0 < water)
      omega
    have hnext_eq : diluteNextRes load res qOut water = res + load * qOut := by
      unfold diluteNextRes
      simp only [hwne, hlne, hqne, Bool.false_or, Bool.false_eq_true, ↓reduceIte,
                 Nat.mod_eq_of_lt hlt_step]
      omega
    obtain ⟨hlt_k, hres_k⟩ := ih (diluteNextRes load res qOut water) (by omega) hlat
    rw [hnext_eq] at hlt_k hres_k
    have harith : res + load * qOut + k * (load * qOut) = res + (k + 1) * (load * qOut) := by
      rw [Nat.add_mul, Nat.one_mul]
      omega
    refine ⟨by omega, ?_⟩
    rw [hnext_eq]
    exact Eq.trans hres_k harith

/-- 16. General Constructive Finite-Tick Dilute-Sediment Advection Theorem:
    Whenever `load ≥ 1`, `1 ≤ qOut ≤ water`, `res < water`, and `res + k * (load * qOut) ≥ water`,
    the fractional carry accumulator MUST emit a sediment quantum within `k` ticks (zero pinning!). -/
theorem dilute_carry_finite_tick_advection {load qOut water k res : Nat}
    (hload : 0 < load) (hq : 0 < qOut) (hcfl : qOut ≤ water) (hres : res < water)
    (hreach : water ≤ res + k * (load * qOut)) :
    (steadyCarryTrace load qOut water k res).2 = true := by
  cases h : (steadyCarryTrace load qOut water k res).2 with
  | true => rfl
  | false =>
    obtain ⟨hlt, _⟩ := steadyCarryTrace_no_emit_residue hload hq hcfl k res hres h
    omega

/-- 17. Exact `bb2b60a0` Dilute-Sediment Closure (`#313` / `#317`):
    For `load = 1` suspended quantum in `water = 16` with steady `qOut = 2`,
    emission is guaranteed within `≤ 8` ticks from ANY starting residue `res < 16`,
    and from `res = 0` emits cleanly on exact tick `8` (and likewise when split `qN=1, qE=1`). -/
theorem dilute_sediment_1_in_16_emits_within_8_ticks (res : Nat) (hres : res < 16) :
    (steadyCarryTrace 1 2 16 8 res).2 = true ∧
    (steadyCarryTrace 1 2 16 7 0).2 = false ∧
    (steadyCarryTrace 1 2 16 7 0).1 = 14 ∧
    diluteEmit 1 14 2 16 = 1 ∧
    diluteNextRes 1 14 2 16 = 0 := by
  have h8 : (steadyCarryTrace 1 2 16 8 res).2 = true :=
    dilute_carry_finite_tick_advection (by omega) (by omega) (by omega) hres (by omega)
  exact ⟨h8, by decide, by decide, by decide, by decide⟩

/-- Old truncated integer advection matching `phase40_watershed.Wrela:311` (`(min load water * qOut) / water`). -/
def buggyTruncatedEmit (load qOut water : Nat) : Nat :=
  if water == 0 then 0 else (min load water * qOut) / water

def buggyTruncatedRun (qOut water : Nat) : Nat → Nat → Nat × Nat
  | 0, load => (load, 0)
  | t + 1, load =>
    let e := buggyTruncatedEmit load qOut water
    let (l', tot) := buggyTruncatedRun qOut water t (load - e)
    (l', e + tot)

/-- 18. Sharp Negative Control (`bb2b60a0` `#313` Dilute Pinning):
    Under truncated `floor(load * qOut / water)`, `load = 1` in `water = 16` with `qOut = 2`
    emits `0` on EVERY tick `t : Nat` (pinned forever, zero cumulative export). -/
theorem neg_truncated_floor_pins_dilute_sediment_forever (t : Nat) :
    buggyTruncatedRun 2 16 t 1 = (1, 0) := by
  induction t with
  | zero => rfl
  | succ k ih =>
    unfold buggyTruncatedRun
    have he : buggyTruncatedEmit 1 2 16 = 0 := by decide
    simp [he, ih]

/-- Naive independent per-edge carry (no shared budget coupling across edges). -/
def buggyNaiveIndependentTwoEdge (load resN resE qN qE water : Nat) : Nat × Nat :=
  (diluteEmit load resN qN water, diluteEmit load resE qE water)

/-- 19. Sharp Negative Control (Multi-Edge Double-Spending):
    Independent per-edge fractional carry without budget coupling double-spends `load = 1`
    into `1 + 1 = 2 > 1` across `(qN=2, qE=2)`, whereas `multiEdgeDiluteCarry` exports
    strictly `1 ≤ load` with `0` phantom mass on dry edges `(qS=0, qW=0)`. -/
theorem neg_naive_independent_multi_edge_double_spends :
    let bad := buggyNaiveIndependentTwoEdge 1 14 14 2 2 16
    bad.1 + bad.2 = 2 ∧
    bad.1 + bad.2 > 1 ∧
    let good := multiEdgeDiluteCarry 1 14 2 2 0 0 16 ⟨0, by decide⟩
    good.1.1 + good.1.2.1 + good.1.2.2.1 + good.1.2.2.2 = 1 ∧
    good.1.2.2.1 = 0 ∧ good.1.2.2.2 = 0 := by
  decide

/-- 20. Sharp Negative Control (Zero-Flux / Dry-Cell No-Phantom Advection):
    Zero water or zero outflow ALWAYS yields zero sediment emission on single and 4-edge carry. -/
theorem neg_zero_flux_or_dry_cell_no_phantom_advection (load res qOut water : Nat) (phase : Fin 4) :
    diluteEmit load res 0 water = 0 ∧
    diluteEmit load res qOut 0 = 0 ∧
    (multiEdgeDiluteCarry load res 0 0 0 0 water phase).1 = (0, 0, 0, 0) := by
  unfold diluteEmit multiEdgeDiluteCarry split4Edges
  simp

/-! ==========================================================================
    PART 3: Combined Concrete Positive Witness
    ========================================================================== -/

/-- 21. Inhabited positive witness combining lake-at-rest static ramp (`waterAbove = 0`),
    perched-cliff guard (`2 ≤ 2`), 8-tick dilute-sediment advection (`1/16` at `qOut = 2`),
    and rotating-priority 4-edge conservation (`qN=1, qE=1` -> `N` at phase 0, `E` at phase 1). -/
theorem witness_hydrology_surface_and_sediment_closure :
    waterAboveClipped staticRampCell true false true false 512 512 = 0 ∧
    waterAboveGuarded staticRampCell true false true false 512 512 2 = 0 ∧
    waterAboveGuarded perchedCliffCell true false true false 512 512 2 = 2 ∧
    (steadyCarryTrace 1 2 16 8 0).2 = true ∧
    (multiEdgeDiluteCarry 1 14 1 1 0 0 16 ⟨0, by decide⟩).1 = (1, 0, 0, 0) ∧
    (multiEdgeDiluteCarry 1 14 1 1 0 0 16 ⟨1, by decide⟩).1 = (0, 1, 0, 0) := by
  decide

end WrelaVerify.HydrologySurfaceClosure
