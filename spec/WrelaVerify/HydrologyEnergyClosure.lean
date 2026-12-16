/- Phase 40 §§3.3.1 & 3.3.3 Formal Closure (`VERIFICATION_BACKLOG.md:57, 59`):
   1. Moving-water gravitational PE + KE + heat dissipation ledger refining
      `std/world_regions.Wrela:150-164` and `cartridges/bench_v2/phase40_basin.Wrela`
      (monotonic PE descent, non-negative/strictly-positive drag dissipation, exact
      `PE + KE + Heat` conservation across direct and cross-seam ticketed transfers,
      signed 32-bit safety, plus sharp negative controls rejecting uphill
      teleportation and zero-work tautology).
   2. Committed M9 water-quality & sediment/snag composition bounds refining
      `std/world_regions.Wrela:168-245`, `std/botany.Wrela:105-171`, and
      `cartridges/bench_v2/phase40_watershed.Wrela` (`flow_speed`, `stagnation_ticks`,
      `suspended_sediment = load`, `dissolved_tannin`, `surface_film`,
      `inundation_ticks`, `drowned_snag ≤ litter`, `conifer_duff`, `exposed_roots`,
      exact bitwise `pack_shore_grade` round-trip, sediment scour/drop conservation,
      plus dry-cell, unclamped-snag, and phantom-sediment negative controls).
   3. Unique ownership & once-only face exchange across directed edges and 2D
      4-neighbor grids refining W1–W6 (`RegionPartition`, `std/world_regions.Wrela:142-144`,
      `phase40_basin.Wrela:194-201`, `phase40_watershed.Wrela:291-356`), with sharp
      duplicate-transfer and double-debit negative controls. -/
import WrelaVerify.RegionExchange
import WrelaVerify.SurfaceMotion
import WrelaVerify.RegionPartition
import WrelaVerify.History

namespace WrelaVerify.HydrologyEnergyClosure
open WrelaVerify.RegionExchange WrelaVerify.RegionPartition WrelaVerify.History

/-! ### Integer clamp & finite-sum helpers -/

/-- Exact integer clamp matching Wrela `clamp(x, lo, hi)`. -/
def clampI (x lo hi : Int) : Int :=
  if x < lo then lo else if x > hi then hi else x

private theorem clampI_bounds (x lo hi : Int) (h : lo ≤ hi) :
    lo ≤ clampI x lo hi ∧ clampI x lo hi ≤ hi := by
  unfold clampI
  split <;> try split
  all_goals omega

/-- Exact finite list sum on `Int`. -/
def listIntSum : List Int → Int
  | [] => 0
  | x :: xs => x + listIntSum xs

private theorem listIntSum_map_add {α : Type} (l : List α) (f g : α → Int) :
    listIntSum (l.map (fun x => f x + g x)) =
    listIntSum (l.map f) + listIntSum (l.map g) := by
  induction l with
  | nil => rfl
  | cons a as ih => simp only [List.map_cons, listIntSum, ih]; omega

private theorem listIntSum_map_sub {α : Type} (l : List α) (f g : α → Int) :
    listIntSum (l.map (fun x => f x - g x)) =
    listIntSum (l.map f) - listIntSum (l.map g) := by
  induction l with
  | nil => rfl
  | cons a as ih => simp only [List.map_cons, listIntSum, ih]; omega

private theorem listIntSum_map_congr {α : Type} (l : List α) (f g : α → Int)
    (h : ∀ x ∈ l, f x = g x) :
    listIntSum (l.map f) = listIntSum (l.map g) := by
  induction l with
  | nil => rfl
  | cons a as ih =>
    simp only [List.map_cons, listIntSum]
    rw [h a (List.mem_cons_self ..), ih (fun x hx => h x (List.mem_cons_of_mem _ hx))]

private theorem listIntSum_map_nonneg {α : Type} (l : List α) (f : α → Int)
    (h : ∀ x ∈ l, 0 ≤ f x) :
    0 ≤ listIntSum (l.map f) := by
  induction l with
  | nil => exact Int.le_refl 0
  | cons a as ih =>
    simp only [List.map_cons, listIntSum]
    have ha := h a (List.mem_cons_self ..)
    have has := ih (fun x hx => h x (List.mem_cons_of_mem _ hx))
    omega

private theorem listIntSum_map_update {α : Type} [DecidableEq α]
    (l : List α) (f : α → Int) (a : α) (v : Int)
    (hnd : l.Nodup) (hmem : a ∈ l) :
    listIntSum (l.map (fun x => if x = a then v else f x)) =
    listIntSum (l.map f) - f a + v := by
  induction l with
  | nil => cases hmem
  | cons b bs ih =>
    rw [List.nodup_cons] at hnd
    simp only [List.map_cons, listIntSum]
    by_cases hba : b = a
    · rcases hba with rfl
      have hrest : listIntSum (bs.map (fun x => if x = b then v else f x)) =
                   listIntSum (bs.map f) := by
        apply listIntSum_map_congr
        intro x hx
        have hne : x ≠ b := fun h => hnd.1 (h ▸ hx)
        simp [hne]
      rw [ite_eq_left rfl, hrest]
      omega
    · have hmem' : a ∈ bs := by
        rcases List.mem_cons.mp hmem with rfl | hb
        · exact absurd rfl hba
        · exact hb
      rw [ite_eq_right hba, ih hnd.2 hmem']
      omega

private theorem listIntSum_map_zero {α : Type} (l : List α) :
    listIntSum (l.map (fun _ => (0 : Int))) = 0 := by
  induction l with
  | nil => rfl
  | cons _ as ih => simp only [List.map_cons, listIntSum, ih]; omega

private theorem listIntSum_swap {α β : Type} (la : List α) (lb : List β) (f : α → β → Int) :
    listIntSum (la.map (fun a => listIntSum (lb.map (fun b => f a b)))) =
    listIntSum (lb.map (fun b => listIntSum (la.map (fun a => f a b)))) := by
  induction la with
  | nil =>
    simp only [List.map_nil, listIntSum]
    exact (listIntSum_map_zero lb).symm
  | cons a as ih =>
    simp only [List.map_cons, listIntSum]
    rw [ih, ← listIntSum_map_add]

/-- Finite sum over `Fin n`. -/
def finSum {n : Nat} (f : Fin n → Int) : Int :=
  listIntSum ((List.finRange n).map f)

private theorem finSum_add {n : Nat} (f g : Fin n → Int) :
    finSum (fun i => f i + g i) = finSum f + finSum g :=
  listIntSum_map_add (List.finRange n) f g

private theorem finSum_sub {n : Nat} (f g : Fin n → Int) :
    finSum (fun i => f i - g i) = finSum f - finSum g :=
  listIntSum_map_sub (List.finRange n) f g

private theorem finSum_update {n : Nat} (f : Fin n → Int) (a : Fin n) (v : Int) :
    finSum (fun i => if i = a then v else f i) = finSum f - f a + v :=
  listIntSum_map_update (List.finRange n) f a v (List.nodup_finRange n) (List.mem_finRange a)

private theorem finSum_add_at {n : Nat} (f : Fin n → Int) (a : Fin n) (d : Int) :
    finSum (fun i => if i = a then f i + d else f i) = finSum f + d := by
  have h : (fun i => if i = a then f i + d else f i) =
      (fun i => if i = a then f a + d else f i) := by
    funext i; by_cases hi : i = a
    · simp [hi]
    · simp [hi]
  rw [h, finSum_update]
  omega

private theorem finSum_update2 {n : Nat} (f : Fin n → Int) {a b : Fin n} (hne : a ≠ b)
    (va vb : Int) :
    finSum (fun i => if i = a then va else if i = b then vb else f i) =
    finSum f - f a - f b + va + vb := by
  have h1 := finSum_update (fun i => if i = b then vb else f i) a va
  have h2 := finSum_update f b vb
  rw [h1, h2, ite_eq_right hne]
  omega

private theorem finSum_swap {n m : Nat} (f : Fin n → Fin m → Int) :
    finSum (fun i => finSum (fun j => f i j)) =
    finSum (fun j => finSum (fun i => f i j)) :=
  listIntSum_swap (List.finRange n) (List.finRange m) f

private theorem finSum_nonneg {n : Nat} (f : Fin n → Int) (h : ∀ i, 0 ≤ f i) :
    0 ≤ finSum f :=
  listIntSum_map_nonneg (List.finRange n) f (fun i _ => h i)

/-! ### Part 1: Moving-Water PE + KE + Heat Dissipation Ledger (`phase40_basin.Wrela`) -/

/-- Exact `std/world_regions.Wrela:150-152` gravitational drop work. -/
def dropWork (accepted headSrc headDst : Int) : Int :=
  if accepted > 0 ∧ headSrc > headDst then accepted * (headSrc - headDst) else 0

/-- Exact `std/world_regions.Wrela:153-155` kinetic energy share (`work >> 2`). -/
def kineticShare (work : Int) : Int :=
  if work > 0 then work / 4 else 0

/-- Exact `std/world_regions.Wrela:156-158` bed-friction heat dissipation share (`work - (work >> 2)`). -/
def dissipatedShare (work : Int) : Int :=
  if work > 0 then work - work / 4 else 0

/-- Exact `std/world_regions.Wrela:162-164` conserved sediment entrainment. -/
def entrainSediment (acceptedWater bedSed transportCap : Int) : Int :=
  clampI (acceptedWater / 4) 0 (min bedSed transportCap)

/-- Exact energy partition theorem for `drop_work`, `kinetic_share`, and `dissipated_share`:
    - `KE + Heat = dropWork` (zero rounding loss),
    - both shares are non-negative,
    - every positive downhill drop produces strictly positive heat dissipation (`≥ 1`),
      and dissipation is at least `3×` kinetic work. -/
theorem dropWork_split_exact (q h1 h2 : Int) :
    let w := dropWork q h1 h2
    kineticShare w + dissipatedShare w = w ∧
    0 ≤ kineticShare w ∧ 0 ≤ dissipatedShare w ∧
    (q > 0 ∧ h1 > h2 →
      w = q * (h1 - h2) ∧ 1 ≤ dissipatedShare w ∧ 3 * kineticShare w ≤ dissipatedShare w) := by
  dsimp only
  unfold dropWork kineticShare dissipatedShare
  by_cases hpos : q > 0 ∧ h1 > h2
  · have hmul : 0 < q * (h1 - h2) := Int.mul_pos hpos.1 (by omega)
    rw [ite_eq_left hpos, ite_eq_left hmul, ite_eq_left hmul]
    refine ⟨by omega, by omega, by omega, ?_⟩
    intro _
    exact ⟨rfl, by omega, by omega⟩
  · rw [ite_eq_right hpos, ite_eq_right (by omega : ¬ ((0 : Int) > 0)),
        ite_eq_right (by omega : ¬ ((0 : Int) > 0))]
    refine ⟨by omega, by omega, by omega, fun hc => absurd hc hpos⟩

/-- Exact bounds for `entrain_sediment`: never negative, never exceeds available bed
    sediment or transport capacity. -/
theorem entrainSediment_bounds (q bed cap : Int) (hbed : 0 ≤ bed) (hcap : 0 ≤ cap) :
    0 ≤ entrainSediment q bed cap ∧
    entrainSediment q bed cap ≤ bed ∧
    entrainSediment q bed cap ≤ cap := by
  unfold entrainSediment
  have hmin : 0 ≤ min bed cap := by omega
  obtain ⟨hlo, hhi⟩ := clampI_bounds (q / 4) 0 (min bed cap) hmin
  exact ⟨hlo, by omega, by omega⟩

/-- Exact 64-reach elevation profile from `cartridges/bench_v2/phase40_basin.Wrela:77-79`. -/
def connectedBasinElev (i : Nat) : Int :=
  if i < 32 then 640 - (i : Int) * 12
  else if i < 56 then 640 - ((i : Int) - 16) * 12
  else 640 - ((i : Int) - 56) * 12

/-- Exact sink predicate from `phase40_basin.Wrela:59`. -/
def connectedBasinIsSink (i : Nat) : Bool :=
  i == 55 || i == 63

/-- Exact seam-source predicate from `phase40_basin.Wrela:56-58`. -/
def connectedBasinIsSeamSrc (i : Nat) : Bool :=
  i == 7 || i == 15 || i == 23 || i == 31 || i == 39 || i == 47

/-- Exact downstream routing from `phase40_basin.Wrela:60-62`. -/
def connectedBasinDownstream (i : Nat) : Nat :=
  if i == 31 then 48 else if connectedBasinIsSink i then i else i + 1

/-- Every non-sink reach in `phase40_basin.Wrela` (all 62 non-sink reaches, including
    both confluence feeders `31 -> 48` and `47 -> 48`) stays in bounds `< 64` and
    drops strictly downhill by exactly `12` elevation units. -/
theorem connectedBasin_elev_strictly_downhill :
    ∀ i : Fin 64,
      connectedBasinIsSink i.val = false →
      connectedBasinDownstream i.val < 64 ∧
      connectedBasinElev i.val - connectedBasinElev (connectedBasinDownstream i.val) = 12 ∧
      0 < connectedBasinElev i.val := by
  decide

/-- Full multi-reach basin state refining `phase40_basin.Wrela:15-48`. -/
structure BasinState (n : Nat) where
  bedElev : Fin n → Int
  water : Fin n → Int
  reservoir : Fin n → Int
  pore : Fin n → Int
  flightW : Fin n → Int
  flightElev : Fin n → Int
  bedSed : Fin n → Int
  suspSed : Fin n → Int
  flightS : Fin n → Int
  kineticWork : Fin n → Int
  heatDissip : Fin n → Int
  ticket : Fin n → Int
  paid : Fin n → Int

def basinWaterTotal {n : Nat} (s : BasinState n) : Int :=
  finSum (fun r => s.water r + s.reservoir r + s.pore r + s.flightW r)

def basinSedTotal {n : Nat} (s : BasinState n) : Int :=
  finSum (fun r => s.bedSed r + s.suspSed r + s.flightS r)

def basinPotentialEnergy {n : Nat} (s : BasinState n) : Int :=
  finSum (fun r => (s.water r + s.reservoir r + s.pore r) * s.bedElev r +
                   s.flightW r * s.flightElev r)

def basinKineticTotal {n : Nat} (s : BasinState n) : Int :=
  finSum s.kineticWork

def basinHeatTotal {n : Nat} (s : BasinState n) : Int :=
  finSum s.heatDissip

def basinTotalEnergy {n : Nat} (s : BasinState n) : Int :=
  basinPotentialEnergy s + basinKineticTotal s + basinHeatTotal s

/-- Exact nonnegativity invariant matching `law nonneg` (`phase40_basin.Wrela:275-280`)
    plus flight-slot elevation consistency (`flightW r > 0 → flightElev r > bedElev r`). -/
def BasinValid {n : Nat} (s : BasinState n) : Prop :=
  ∀ r : Fin n,
    0 ≤ s.water r ∧ 0 ≤ s.reservoir r ∧ 0 ≤ s.pore r ∧ 0 ≤ s.flightW r ∧
    0 ≤ s.bedSed r ∧ 0 ≤ s.suspSed r ∧ 0 ≤ s.flightS r ∧
    0 ≤ s.kineticWork r ∧ 0 ≤ s.heatDissip r ∧
    (s.flightW r > 0 → s.flightElev r > s.bedElev r)

/-- Elementary physical basin transitions matching `phase40_basin.Wrela`. -/
inductive BasinAction (n : Nat) where
  | divert (r : Fin n) (q : Int)
  | seep (r : Fin n) (delta : Int)
  | directTransfer (src dst : Fin n) (q sedOut : Int)
  | seamLaunch (src dst : Fin n) (q sedOut : Int)
  | seamRelease (dst : Fin n)

/-- Executable total basin step refining `phase40_basin.Wrela`. -/
def basinStepExec {n : Nat} (s : BasinState n) : BasinAction n → BasinState n
  | .divert r q =>
    if 0 ≤ q ∧ q ≤ s.water r then
      { s with
        water := fun i => if i = r then s.water i - q else s.water i
        reservoir := fun i => if i = r then s.reservoir i + q else s.reservoir i }
    else s
  | .seep r delta =>
    if -s.pore r ≤ delta ∧ delta ≤ s.water r then
      { s with
        water := fun i => if i = r then s.water i - delta else s.water i
        pore := fun i => if i = r then s.pore i + delta else s.pore i }
    else s
  | .directTransfer src dst q sedOut =>
    if src ≠ dst ∧ s.bedElev src > s.bedElev dst ∧
       0 ≤ q ∧ q ≤ s.water src ∧
       0 ≤ sedOut ∧ sedOut ≤ s.bedSed src + s.suspSed src then
      let fromSusp := min sedOut (s.suspSed src)
      let fromBed := sedOut - fromSusp
      let w := dropWork q (s.bedElev src) (s.bedElev dst)
      { s with
        water := fun i => if i = src then s.water i - q else if i = dst then s.water i + q else s.water i
        bedSed := fun i => if i = src then s.bedSed i - fromBed else s.bedSed i
        suspSed := fun i => if i = src then s.suspSed i - fromSusp else if i = dst then s.suspSed i + sedOut else s.suspSed i
        kineticWork := fun i => if i = dst then s.kineticWork i + kineticShare w else s.kineticWork i
        heatDissip := fun i => if i = dst then s.heatDissip i + dissipatedShare w else s.heatDissip i }
    else s
  | .seamLaunch src dst q sedOut =>
    if src ≠ dst ∧ s.bedElev src > s.bedElev dst ∧
       s.flightW dst = 0 ∧
       0 ≤ q ∧ q ≤ s.water src ∧
       0 ≤ sedOut ∧ sedOut ≤ s.bedSed src + s.suspSed src then
      let fromSusp := min sedOut (s.suspSed src)
      let fromBed := sedOut - fromSusp
      { s with
        water := fun i => if i = src then s.water i - q else s.water i
        flightW := fun i => if i = dst then s.flightW i + q else s.flightW i
        flightElev := fun i => if i = dst then (if q > 0 then s.bedElev src else 0) else s.flightElev i
        bedSed := fun i => if i = src then s.bedSed i - fromBed else s.bedSed i
        suspSed := fun i => if i = src then s.suspSed i - fromSusp else s.suspSed i
        flightS := fun i => if i = dst then s.flightS i + sedOut else s.flightS i
        ticket := fun i => if i = dst then (if q > 0 then s.ticket i + 1 else s.ticket i) else s.ticket i }
    else s
  | .seamRelease dst =>
    if s.flightW dst > 0 ∧ s.ticket dst = s.paid dst + 1 then
      let relW := s.flightW dst
      let relS := s.flightS dst
      let w := dropWork relW (s.flightElev dst) (s.bedElev dst)
      { s with
        water := fun i => if i = dst then s.water i + relW else s.water i
        flightW := fun i => if i = dst then 0 else s.flightW i
        flightElev := fun i => if i = dst then 0 else s.flightElev i
        suspSed := fun i => if i = dst then s.suspSed i + relS else s.suspSed i
        flightS := fun i => if i = dst then 0 else s.flightS i
        kineticWork := fun i => if i = dst then s.kineticWork i + kineticShare w else s.kineticWork i
        heatDissip := fun i => if i = dst then s.heatDissip i + dissipatedShare w else s.heatDissip i
        paid := fun i => if i = dst then s.ticket i else s.paid i }
    else s

/-- Helper: potential energy change when shifting `q` water from `src` to `dst`. -/
private theorem pe_shift_water {n : Nat} (s : BasinState n) (src dst : Fin n) (q : Int)
    (hne : src ≠ dst) :
    finSum (fun i =>
      ((if i = src then s.water i - q else if i = dst then s.water i + q else s.water i) +
        s.reservoir i + s.pore i) * s.bedElev i + s.flightW i * s.flightElev i) =
    basinPotentialEnergy s - q * s.bedElev src + q * s.bedElev dst := by
  unfold basinPotentialEnergy
  have hstep : (fun i =>
      ((if i = src then s.water i - q else if i = dst then s.water i + q else s.water i) +
        s.reservoir i + s.pore i) * s.bedElev i + s.flightW i * s.flightElev i) =
      (fun i =>
        if i = src then
          ((s.water src + s.reservoir src + s.pore src) * s.bedElev src +
            s.flightW src * s.flightElev src) - q * s.bedElev src
        else if i = dst then
          ((s.water dst + s.reservoir dst + s.pore dst) * s.bedElev dst +
            s.flightW dst * s.flightElev dst) + q * s.bedElev dst
        else
          (s.water i + s.reservoir i + s.pore i) * s.bedElev i +
            s.flightW i * s.flightElev i) := by
    funext i
    by_cases h1 : i = src
    · rcases h1 with rfl
      simp only [↓reduceIte]
      have hlin : (s.water i - q + s.reservoir i + s.pore i) * s.bedElev i =
          (s.water i + s.reservoir i + s.pore i) * s.bedElev i - q * s.bedElev i := by
        rw [show s.water i - q + s.reservoir i + s.pore i =
            (s.water i + s.reservoir i + s.pore i) - q by omega, Int.sub_mul]
      omega
    · by_cases h2 : i = dst
      · rcases h2 with rfl
        simp only [h1, ↓reduceIte]
        have hlin : (s.water i + q + s.reservoir i + s.pore i) * s.bedElev i =
            (s.water i + s.reservoir i + s.pore i) * s.bedElev i + q * s.bedElev i := by
          rw [show s.water i + q + s.reservoir i + s.pore i =
              (s.water i + s.reservoir i + s.pore i) + q by omega, Int.add_mul]
        omega
      · simp [h1, h2]
  rw [hstep, finSum_update2 _ hne]
  omega

/-- Main single-step basin ledger theorem: every transition conserves water, sediment,
    and total mechanical+thermal energy (`PE + KE + Heat`), monotonically decreases PE,
    monotonically increases KE and dissipated heat, and preserves `BasinValid`. -/
theorem basinStep_conserves_and_dissipates {n : Nat} (s : BasinState n)
    (hvalid : BasinValid s) (a : BasinAction n) :
    let s' := basinStepExec s a
    basinWaterTotal s' = basinWaterTotal s ∧
    basinSedTotal s' = basinSedTotal s ∧
    basinTotalEnergy s' = basinTotalEnergy s ∧
    basinPotentialEnergy s' ≤ basinPotentialEnergy s ∧
    basinKineticTotal s ≤ basinKineticTotal s' ∧
    basinHeatTotal s ≤ basinHeatTotal s' ∧
    BasinValid s' := by
  cases a with
  | divert r q =>
    dsimp only [basinStepExec]
    split
    · rename_i hadm
      have hw : basinWaterTotal { s with
          water := fun i => if i = r then s.water i - q else s.water i
          reservoir := fun i => if i = r then s.reservoir i + q else s.reservoir i } =
          basinWaterTotal s := by
        unfold basinWaterTotal
        apply listIntSum_map_congr; intro i _
        by_cases h : i = r
        · rcases h with rfl; simp; omega
        · simp [h]
      have hpe : basinPotentialEnergy { s with
          water := fun i => if i = r then s.water i - q else s.water i
          reservoir := fun i => if i = r then s.reservoir i + q else s.reservoir i } =
          basinPotentialEnergy s := by
        unfold basinPotentialEnergy
        apply listIntSum_map_congr; intro i _
        by_cases h : i = r
        · rcases h with rfl; simp
          have : s.water i - q + (s.reservoir i + q) + s.pore i =
              s.water i + s.reservoir i + s.pore i := by omega
          rw [this]
        · simp [h]
      refine ⟨hw, rfl, ?_, by omega, Int.le_refl _, Int.le_refl _, ?_⟩
      · unfold basinTotalEnergy; rw [hpe]; rfl
      · intro i; have hv := hvalid i
        by_cases h : i = r
        · rcases h with rfl; simp; omega
        · simp [h]; exact hv
    · exact ⟨rfl, rfl, rfl, Int.le_refl _, Int.le_refl _, Int.le_refl _, hvalid⟩
  | seep r delta =>
    dsimp only [basinStepExec]
    split
    · rename_i hadm
      have hw : basinWaterTotal { s with
          water := fun i => if i = r then s.water i - delta else s.water i
          pore := fun i => if i = r then s.pore i + delta else s.pore i } =
          basinWaterTotal s := by
        unfold basinWaterTotal
        apply listIntSum_map_congr; intro i _
        by_cases h : i = r
        · rcases h with rfl; simp; omega
        · simp [h]
      have hpe : basinPotentialEnergy { s with
          water := fun i => if i = r then s.water i - delta else s.water i
          pore := fun i => if i = r then s.pore i + delta else s.pore i } =
          basinPotentialEnergy s := by
        unfold basinPotentialEnergy
        apply listIntSum_map_congr; intro i _
        by_cases h : i = r
        · rcases h with rfl; simp
          have : s.water i - delta + s.reservoir i + (s.pore i + delta) =
              s.water i + s.reservoir i + s.pore i := by omega
          rw [this]
        · simp [h]
      refine ⟨hw, rfl, ?_, by omega, Int.le_refl _, Int.le_refl _, ?_⟩
      · unfold basinTotalEnergy; rw [hpe]; rfl
      · intro i; have hv := hvalid i
        by_cases h : i = r
        · rcases h with rfl; simp; omega
        · simp [h]; exact hv
    · exact ⟨rfl, rfl, rfl, Int.le_refl _, Int.le_refl _, Int.le_refl _, hvalid⟩
  | directTransfer src dst q sedOut =>
    dsimp only [basinStepExec]
    split
    · rename_i hadm
      obtain ⟨hne, helev, hq0, hqle, hs0, hsle⟩ := hadm
      let w := dropWork q (s.bedElev src) (s.bedElev dst)
      obtain ⟨hsplit, hke0, hhd0, hdw⟩ := dropWork_split_exact q (s.bedElev src) (s.bedElev dst)
      have hw_eq : w = q * (s.bedElev src - s.bedElev dst) := by
        by_cases hqp : q > 0
        · exact (hdw ⟨hqp, helev⟩).1
        · have hqz : q = 0 := by omega
          rcases hqz with rfl; simp [w, dropWork]
      have hw0 : 0 ≤ w := by change 0 ≤ dropWork q (s.bedElev src) (s.bedElev dst); omega
      have hwater : basinWaterTotal { s with
          water := fun i => if i = src then s.water i - q else if i = dst then s.water i + q else s.water i
          bedSed := fun i => if i = src then s.bedSed i - (sedOut - min sedOut (s.suspSed src)) else s.bedSed i
          suspSed := fun i => if i = src then s.suspSed i - min sedOut (s.suspSed src) else if i = dst then s.suspSed i + sedOut else s.suspSed i
          kineticWork := fun i => if i = dst then s.kineticWork i + kineticShare w else s.kineticWork i
          heatDissip := fun i => if i = dst then s.heatDissip i + dissipatedShare w else s.heatDissip i } =
          basinWaterTotal s := by
        unfold basinWaterTotal
        have hstep : (fun i =>
            (if i = src then s.water i - q else if i = dst then s.water i + q else s.water i) +
            s.reservoir i + s.pore i + s.flightW i) =
            (fun i => if i = src then (s.water src + s.reservoir src + s.pore src + s.flightW src) - q
              else if i = dst then (s.water dst + s.reservoir dst + s.pore dst + s.flightW dst) + q
              else s.water i + s.reservoir i + s.pore i + s.flightW i) := by
          funext i; by_cases h1 : i = src
          · rcases h1 with rfl; simp; omega
          · by_cases h2 : i = dst
            · rcases h2 with rfl; simp [h1]; omega
            · simp [h1, h2]
        rw [hstep, finSum_update2 _ hne]
        omega
      have hsed : basinSedTotal { s with
          water := fun i => if i = src then s.water i - q else if i = dst then s.water i + q else s.water i
          bedSed := fun i => if i = src then s.bedSed i - (sedOut - min sedOut (s.suspSed src)) else s.bedSed i
          suspSed := fun i => if i = src then s.suspSed i - min sedOut (s.suspSed src) else if i = dst then s.suspSed i + sedOut else s.suspSed i
          kineticWork := fun i => if i = dst then s.kineticWork i + kineticShare w else s.kineticWork i
          heatDissip := fun i => if i = dst then s.heatDissip i + dissipatedShare w else s.heatDissip i } =
          basinSedTotal s := by
        unfold basinSedTotal
        have hstep : (fun i =>
            (if i = src then s.bedSed i - (sedOut - min sedOut (s.suspSed src)) else s.bedSed i) +
            (if i = src then s.suspSed i - min sedOut (s.suspSed src) else if i = dst then s.suspSed i + sedOut else s.suspSed i) +
            s.flightS i) =
            (fun i => if i = src then (s.bedSed src + s.suspSed src + s.flightS src) - sedOut
              else if i = dst then (s.bedSed dst + s.suspSed dst + s.flightS dst) + sedOut
              else s.bedSed i + s.suspSed i + s.flightS i) := by
          funext i; by_cases h1 : i = src
          · rcases h1 with rfl; simp; omega
          · by_cases h2 : i = dst
            · rcases h2 with rfl; simp [h1]; omega
            · simp [h1, h2]
        rw [hstep, finSum_update2 _ hne]
        omega
      have hpe : basinPotentialEnergy { s with
          water := fun i => if i = src then s.water i - q else if i = dst then s.water i + q else s.water i
          bedSed := fun i => if i = src then s.bedSed i - (sedOut - min sedOut (s.suspSed src)) else s.bedSed i
          suspSed := fun i => if i = src then s.suspSed i - min sedOut (s.suspSed src) else if i = dst then s.suspSed i + sedOut else s.suspSed i
          kineticWork := fun i => if i = dst then s.kineticWork i + kineticShare w else s.kineticWork i
          heatDissip := fun i => if i = dst then s.heatDissip i + dissipatedShare w else s.heatDissip i } =
          basinPotentialEnergy s - w := by
        have hshift := pe_shift_water s src dst q hne
        have hsub : q * (s.bedElev src - s.bedElev dst) = q * s.bedElev src - q * s.bedElev dst :=
          Int.mul_sub q (s.bedElev src) (s.bedElev dst)
        unfold basinPotentialEnergy at *
        dsimp only
        omega
      have hke : basinKineticTotal { s with
          water := fun i => if i = src then s.water i - q else if i = dst then s.water i + q else s.water i
          bedSed := fun i => if i = src then s.bedSed i - (sedOut - min sedOut (s.suspSed src)) else s.bedSed i
          suspSed := fun i => if i = src then s.suspSed i - min sedOut (s.suspSed src) else if i = dst then s.suspSed i + sedOut else s.suspSed i
          kineticWork := fun i => if i = dst then s.kineticWork i + kineticShare w else s.kineticWork i
          heatDissip := fun i => if i = dst then s.heatDissip i + dissipatedShare w else s.heatDissip i } =
          basinKineticTotal s + kineticShare w := by
        unfold basinKineticTotal; exact finSum_add_at s.kineticWork dst (kineticShare w)
      have hhd : basinHeatTotal { s with
          water := fun i => if i = src then s.water i - q else if i = dst then s.water i + q else s.water i
          bedSed := fun i => if i = src then s.bedSed i - (sedOut - min sedOut (s.suspSed src)) else s.bedSed i
          suspSed := fun i => if i = src then s.suspSed i - min sedOut (s.suspSed src) else if i = dst then s.suspSed i + sedOut else s.suspSed i
          kineticWork := fun i => if i = dst then s.kineticWork i + kineticShare w else s.kineticWork i
          heatDissip := fun i => if i = dst then s.heatDissip i + dissipatedShare w else s.heatDissip i } =
          basinHeatTotal s + dissipatedShare w := by
        unfold basinHeatTotal; exact finSum_add_at s.heatDissip dst (dissipatedShare w)
      dsimp only [w] at hpe hke hhd hw0
      refine ⟨hwater, hsed, ?_, by omega, by omega, by omega, ?_⟩
      · unfold basinTotalEnergy; rw [hpe, hke, hhd]; omega
      · intro i; have hv := hvalid i
        by_cases h1 : i = src
        · rcases h1 with rfl; simp [hne]; omega
        · by_cases h2 : i = dst
          · rcases h2 with rfl; simp [h1]; omega
          · simp [h1, h2]; exact hv
    · exact ⟨rfl, rfl, rfl, Int.le_refl _, Int.le_refl _, Int.le_refl _, hvalid⟩
  | seamLaunch src dst q sedOut =>
    dsimp only [basinStepExec]
    split
    · rename_i hadm
      obtain ⟨hne, helev, hfz, hq0, hqle, hs0, hsle⟩ := hadm
      have hwater : basinWaterTotal { s with
          water := fun i => if i = src then s.water i - q else s.water i
          flightW := fun i => if i = dst then s.flightW i + q else s.flightW i
          flightElev := fun i => if i = dst then (if q > 0 then s.bedElev src else 0) else s.flightElev i
          bedSed := fun i => if i = src then s.bedSed i - (sedOut - min sedOut (s.suspSed src)) else s.bedSed i
          suspSed := fun i => if i = src then s.suspSed i - min sedOut (s.suspSed src) else s.suspSed i
          flightS := fun i => if i = dst then s.flightS i + sedOut else s.flightS i
          ticket := fun i => if i = dst then (if q > 0 then s.ticket i + 1 else s.ticket i) else s.ticket i } =
          basinWaterTotal s := by
        unfold basinWaterTotal
        have hstep : (fun i =>
            (if i = src then s.water i - q else s.water i) + s.reservoir i + s.pore i +
            (if i = dst then s.flightW i + q else s.flightW i)) =
            (fun i => if i = src then (s.water src + s.reservoir src + s.pore src + s.flightW src) - q
              else if i = dst then (s.water dst + s.reservoir dst + s.pore dst + s.flightW dst) + q
              else s.water i + s.reservoir i + s.pore i + s.flightW i) := by
          funext i; by_cases h1 : i = src
          · rcases h1 with rfl; simp [hne]; omega
          · by_cases h2 : i = dst
            · rcases h2 with rfl; simp [h1]; omega
            · simp [h1, h2]
        rw [hstep, finSum_update2 _ hne]
        omega
      have hsed : basinSedTotal { s with
          water := fun i => if i = src then s.water i - q else s.water i
          flightW := fun i => if i = dst then s.flightW i + q else s.flightW i
          flightElev := fun i => if i = dst then (if q > 0 then s.bedElev src else 0) else s.flightElev i
          bedSed := fun i => if i = src then s.bedSed i - (sedOut - min sedOut (s.suspSed src)) else s.bedSed i
          suspSed := fun i => if i = src then s.suspSed i - min sedOut (s.suspSed src) else s.suspSed i
          flightS := fun i => if i = dst then s.flightS i + sedOut else s.flightS i
          ticket := fun i => if i = dst then (if q > 0 then s.ticket i + 1 else s.ticket i) else s.ticket i } =
          basinSedTotal s := by
        unfold basinSedTotal
        have hstep : (fun i =>
            (if i = src then s.bedSed i - (sedOut - min sedOut (s.suspSed src)) else s.bedSed i) +
            (if i = src then s.suspSed i - min sedOut (s.suspSed src) else s.suspSed i) +
            (if i = dst then s.flightS i + sedOut else s.flightS i)) =
            (fun i => if i = src then (s.bedSed src + s.suspSed src + s.flightS src) - sedOut
              else if i = dst then (s.bedSed dst + s.suspSed dst + s.flightS dst) + sedOut
              else s.bedSed i + s.suspSed i + s.flightS i) := by
          funext i; by_cases h1 : i = src
          · rcases h1 with rfl; simp [hne]; omega
          · by_cases h2 : i = dst
            · rcases h2 with rfl; simp [h1]; omega
            · simp [h1, h2]
        rw [hstep, finSum_update2 _ hne]
        omega
      have hpe : basinPotentialEnergy { s with
          water := fun i => if i = src then s.water i - q else s.water i
          flightW := fun i => if i = dst then s.flightW i + q else s.flightW i
          flightElev := fun i => if i = dst then (if q > 0 then s.bedElev src else 0) else s.flightElev i
          bedSed := fun i => if i = src then s.bedSed i - (sedOut - min sedOut (s.suspSed src)) else s.bedSed i
          suspSed := fun i => if i = src then s.suspSed i - min sedOut (s.suspSed src) else s.suspSed i
          flightS := fun i => if i = dst then s.flightS i + sedOut else s.flightS i
          ticket := fun i => if i = dst then (if q > 0 then s.ticket i + 1 else s.ticket i) else s.ticket i } =
          basinPotentialEnergy s := by
        unfold basinPotentialEnergy
        have hstep : (fun i =>
            ((if i = src then s.water i - q else s.water i) + s.reservoir i + s.pore i) * s.bedElev i +
            (if i = dst then s.flightW i + q else s.flightW i) *
            (if i = dst then (if q > 0 then s.bedElev src else 0) else s.flightElev i)) =
            (fun i =>
              if i = src then
                ((s.water src + s.reservoir src + s.pore src) * s.bedElev src +
                  s.flightW src * s.flightElev src) - q * s.bedElev src
              else if i = dst then
                ((s.water dst + s.reservoir dst + s.pore dst) * s.bedElev dst +
                  s.flightW dst * s.flightElev dst) + q * s.bedElev src
              else
                (s.water i + s.reservoir i + s.pore i) * s.bedElev i +
                  s.flightW i * s.flightElev i) := by
          funext i; by_cases h1 : i = src
          · rcases h1 with rfl; simp only [↓reduceIte, hne]
            have hlin : (s.water i - q + s.reservoir i + s.pore i) * s.bedElev i =
                (s.water i + s.reservoir i + s.pore i) * s.bedElev i - q * s.bedElev i := by
              rw [show s.water i - q + s.reservoir i + s.pore i =
                  (s.water i + s.reservoir i + s.pore i) - q by omega, Int.sub_mul]
            omega
          · by_cases h2 : i = dst
            · rcases h2 with rfl; simp only [h1, ↓reduceIte, hfz]
              by_cases hqp : q > 0
              · simp [hqp]
              · have hqz : q = 0 := by omega
                rcases hqz with rfl; simp
            · simp [h1, h2]
        rw [hstep, finSum_update2 _ hne]
        omega
      refine ⟨hwater, hsed, ?_, by omega, Int.le_refl _, Int.le_refl _, ?_⟩
      · unfold basinTotalEnergy; rw [hpe]; rfl
      · intro i; have hv := hvalid i
        by_cases h1 : i = src
        · rcases h1 with rfl; simp [hne]; omega
        · by_cases h2 : i = dst
          · rcases h2 with rfl; simp only [h1, ↓reduceIte]
            refine ⟨hv.1, hv.2.1, hv.2.2.1, by omega, hv.2.2.2.2.1, hv.2.2.2.2.2.1,
              by omega, hv.2.2.2.2.2.2.2.1, hv.2.2.2.2.2.2.2.2.1, ?_⟩
            intro hpos
            have hqp : q > 0 := by omega
            simp [hqp, helev]
          · simp [h1, h2]; exact hv
    · exact ⟨rfl, rfl, rfl, Int.le_refl _, Int.le_refl _, Int.le_refl _, hvalid⟩
  | seamRelease dst =>
    dsimp only [basinStepExec]
    split
    · rename_i hadm
      obtain ⟨hfwpos, _⟩ := hadm
      have hvDst := hvalid dst
      have helev : s.flightElev dst > s.bedElev dst := hvDst.2.2.2.2.2.2.2.2.2 hfwpos
      let relW := s.flightW dst
      let relS := s.flightS dst
      let w := dropWork relW (s.flightElev dst) (s.bedElev dst)
      obtain ⟨hsplit, hke0, hhd0, hdw⟩ := dropWork_split_exact relW (s.flightElev dst) (s.bedElev dst)
      obtain ⟨hw_eq, _, _⟩ := hdw ⟨hfwpos, helev⟩
      have hw0 : 0 ≤ w := by change 0 ≤ dropWork relW (s.flightElev dst) (s.bedElev dst); omega
      have hwater : basinWaterTotal { s with
          water := fun i => if i = dst then s.water i + relW else s.water i
          flightW := fun i => if i = dst then 0 else s.flightW i
          flightElev := fun i => if i = dst then 0 else s.flightElev i
          suspSed := fun i => if i = dst then s.suspSed i + relS else s.suspSed i
          flightS := fun i => if i = dst then 0 else s.flightS i
          kineticWork := fun i => if i = dst then s.kineticWork i + kineticShare w else s.kineticWork i
          heatDissip := fun i => if i = dst then s.heatDissip i + dissipatedShare w else s.heatDissip i
          paid := fun i => if i = dst then s.ticket i else s.paid i } =
          basinWaterTotal s := by
        unfold basinWaterTotal
        apply listIntSum_map_congr; intro i _
        by_cases h : i = dst
        · rcases h with rfl; simp [relW]; omega
        · simp [h]
      have hsed : basinSedTotal { s with
          water := fun i => if i = dst then s.water i + relW else s.water i
          flightW := fun i => if i = dst then 0 else s.flightW i
          flightElev := fun i => if i = dst then 0 else s.flightElev i
          suspSed := fun i => if i = dst then s.suspSed i + relS else s.suspSed i
          flightS := fun i => if i = dst then 0 else s.flightS i
          kineticWork := fun i => if i = dst then s.kineticWork i + kineticShare w else s.kineticWork i
          heatDissip := fun i => if i = dst then s.heatDissip i + dissipatedShare w else s.heatDissip i
          paid := fun i => if i = dst then s.ticket i else s.paid i } =
          basinSedTotal s := by
        unfold basinSedTotal
        apply listIntSum_map_congr; intro i _
        by_cases h : i = dst
        · rcases h with rfl; simp [relS]; omega
        · simp [h]
      have hpe : basinPotentialEnergy { s with
          water := fun i => if i = dst then s.water i + relW else s.water i
          flightW := fun i => if i = dst then 0 else s.flightW i
          flightElev := fun i => if i = dst then 0 else s.flightElev i
          suspSed := fun i => if i = dst then s.suspSed i + relS else s.suspSed i
          flightS := fun i => if i = dst then 0 else s.flightS i
          kineticWork := fun i => if i = dst then s.kineticWork i + kineticShare w else s.kineticWork i
          heatDissip := fun i => if i = dst then s.heatDissip i + dissipatedShare w else s.heatDissip i
          paid := fun i => if i = dst then s.ticket i else s.paid i } =
          basinPotentialEnergy s - w := by
        unfold basinPotentialEnergy
        have hstep : (fun i =>
            ((if i = dst then s.water i + relW else s.water i) + s.reservoir i + s.pore i) * s.bedElev i +
            (if i = dst then 0 else s.flightW i) * (if i = dst then 0 else s.flightElev i)) =
            (fun i =>
              if i = dst then
                ((s.water dst + s.reservoir dst + s.pore dst) * s.bedElev dst +
                  s.flightW dst * s.flightElev dst) - w
              else
                (s.water i + s.reservoir i + s.pore i) * s.bedElev i +
                  s.flightW i * s.flightElev i) := by
          funext i; by_cases h : i = dst
          · rcases h with rfl; simp only [↓reduceIte]
            have hlin : (s.water i + relW + s.reservoir i + s.pore i) * s.bedElev i =
                (s.water i + s.reservoir i + s.pore i) * s.bedElev i + relW * s.bedElev i := by
              rw [show s.water i + relW + s.reservoir i + s.pore i =
                  (s.water i + s.reservoir i + s.pore i) + relW by omega, Int.add_mul]
            have hsub : relW * (s.flightElev i - s.bedElev i) =
                relW * s.flightElev i - relW * s.bedElev i :=
              Int.mul_sub relW (s.flightElev i) (s.bedElev i)
            dsimp only [relW, w] at hlin hsub hw_eq ⊢
            omega
          · simp [h]
        rw [hstep, finSum_update]
        omega
      have hke : basinKineticTotal { s with
          water := fun i => if i = dst then s.water i + relW else s.water i
          flightW := fun i => if i = dst then 0 else s.flightW i
          flightElev := fun i => if i = dst then 0 else s.flightElev i
          suspSed := fun i => if i = dst then s.suspSed i + relS else s.suspSed i
          flightS := fun i => if i = dst then 0 else s.flightS i
          kineticWork := fun i => if i = dst then s.kineticWork i + kineticShare w else s.kineticWork i
          heatDissip := fun i => if i = dst then s.heatDissip i + dissipatedShare w else s.heatDissip i
          paid := fun i => if i = dst then s.ticket i else s.paid i } =
          basinKineticTotal s + kineticShare w := by
        unfold basinKineticTotal; exact finSum_add_at s.kineticWork dst (kineticShare w)
      have hhd : basinHeatTotal { s with
          water := fun i => if i = dst then s.water i + relW else s.water i
          flightW := fun i => if i = dst then 0 else s.flightW i
          flightElev := fun i => if i = dst then 0 else s.flightElev i
          suspSed := fun i => if i = dst then s.suspSed i + relS else s.suspSed i
          flightS := fun i => if i = dst then 0 else s.flightS i
          kineticWork := fun i => if i = dst then s.kineticWork i + kineticShare w else s.kineticWork i
          heatDissip := fun i => if i = dst then s.heatDissip i + dissipatedShare w else s.heatDissip i
          paid := fun i => if i = dst then s.ticket i else s.paid i } =
          basinHeatTotal s + dissipatedShare w := by
        unfold basinHeatTotal; exact finSum_add_at s.heatDissip dst (dissipatedShare w)
      dsimp only [w, relW, relS] at hwater hsed hpe hke hhd hw0 hsplit hke0 hhd0 hw_eq
      refine ⟨hwater, hsed, ?_, by omega, by omega, by omega, ?_⟩
      · unfold basinTotalEnergy; rw [hpe, hke, hhd]; omega
      · intro i; have hv := hvalid i
        by_cases h : i = dst
        · rcases h with rfl; simp only [↓reduceIte]; omega
        · simp [h]; exact hv
    · exact ⟨rfl, rfl, rfl, Int.le_refl _, Int.le_refl _, Int.le_refl _, hvalid⟩

/-- Strict dissipation on every non-zero downhill move: `PE` strictly drops and
    `heatDissip` strictly increases (`≥ 1`). -/
theorem basinStep_strict_dissipation {n : Nat} (s : BasinState n)
    (src dst : Fin n) (q sedOut : Int)
    (hne : src ≠ dst) (helev : s.bedElev src > s.bedElev dst)
    (hqpos : q > 0) (hqle : q ≤ s.water src)
    (hs0 : 0 ≤ sedOut) (hsle : sedOut ≤ s.bedSed src + s.suspSed src) :
    let s' := basinStepExec s (.directTransfer src dst q sedOut)
    basinPotentialEnergy s' < basinPotentialEnergy s ∧
    basinHeatTotal s < basinHeatTotal s' := by
  dsimp only [basinStepExec]
  have hadm : src ≠ dst ∧ s.bedElev src > s.bedElev dst ∧ 0 ≤ q ∧ q ≤ s.water src ∧
      0 ≤ sedOut ∧ sedOut ≤ s.bedSed src + s.suspSed src :=
    ⟨hne, helev, by omega, hqle, hs0, hsle⟩
  rw [ite_eq_left hadm]
  let w := dropWork q (s.bedElev src) (s.bedElev dst)
  obtain ⟨_, _, _, hdw⟩ := dropWork_split_exact q (s.bedElev src) (s.bedElev dst)
  obtain ⟨hw_eq, hd1, _⟩ := hdw ⟨hqpos, helev⟩
  have hmul : 0 < q * (s.bedElev src - s.bedElev dst) := Int.mul_pos hqpos (by omega)
  have hpe : basinPotentialEnergy { s with
      water := fun i => if i = src then s.water i - q else if i = dst then s.water i + q else s.water i
      bedSed := fun i => if i = src then s.bedSed i - (sedOut - min sedOut (s.suspSed src)) else s.bedSed i
      suspSed := fun i => if i = src then s.suspSed i - min sedOut (s.suspSed src) else if i = dst then s.suspSed i + sedOut else s.suspSed i
      kineticWork := fun i => if i = dst then s.kineticWork i + kineticShare w else s.kineticWork i
      heatDissip := fun i => if i = dst then s.heatDissip i + dissipatedShare w else s.heatDissip i } =
      basinPotentialEnergy s - w := by
    have hshift := pe_shift_water s src dst q hne
    have hsub : q * (s.bedElev src - s.bedElev dst) = q * s.bedElev src - q * s.bedElev dst :=
      Int.mul_sub q (s.bedElev src) (s.bedElev dst)
    unfold basinPotentialEnergy at *
    dsimp only
    omega
  have hhd : basinHeatTotal { s with
      water := fun i => if i = src then s.water i - q else if i = dst then s.water i + q else s.water i
      bedSed := fun i => if i = src then s.bedSed i - (sedOut - min sedOut (s.suspSed src)) else s.bedSed i
      suspSed := fun i => if i = src then s.suspSed i - min sedOut (s.suspSed src) else if i = dst then s.suspSed i + sedOut else s.suspSed i
      kineticWork := fun i => if i = dst then s.kineticWork i + kineticShare w else s.kineticWork i
      heatDissip := fun i => if i = dst then s.heatDissip i + dissipatedShare w else s.heatDissip i } =
      basinHeatTotal s + dissipatedShare w := by
    unfold basinHeatTotal; exact finSum_add_at s.heatDissip dst (dissipatedShare w)
  dsimp only [w] at hpe hhd hw_eq
  omega

/-- History lift via `History.preserve`: across arbitrary multi-step `History.advance`
    traces and policies, water, sediment, and `PE + KE + Heat` remain exactly conserved,
    `PE` decreases monotonically, `KE` and `Heat` increase monotonically, and `BasinValid`
    holds at every committed prefix. -/
theorem basin_history_energy_closed {n : Nat} {D F R : Type}
    (p : Policy (BasinState n) D F R) (c : Cursor (BasinState n) D F R)
    (hvalid : BasinValid c.state.world) (acts : List (BasinAction n)) :
    let final := (History.advance p basinStepExec c acts).state.world
    basinWaterTotal final = basinWaterTotal c.state.world ∧
    basinSedTotal final = basinSedTotal c.state.world ∧
    basinTotalEnergy final = basinTotalEnergy c.state.world ∧
    basinPotentialEnergy final ≤ basinPotentialEnergy c.state.world ∧
    basinKineticTotal c.state.world ≤ basinKineticTotal final ∧
    basinHeatTotal c.state.world ≤ basinHeatTotal final ∧
    BasinValid final := by
  let s0 := c.state.world
  let Inv : BasinState n → Prop := fun s =>
    basinWaterTotal s = basinWaterTotal s0 ∧
    basinSedTotal s = basinSedTotal s0 ∧
    basinTotalEnergy s = basinTotalEnergy s0 ∧
    basinPotentialEnergy s ≤ basinPotentialEnergy s0 ∧
    basinKineticTotal s0 ≤ basinKineticTotal s ∧
    basinHeatTotal s0 ≤ basinHeatTotal s ∧
    BasinValid s
  apply History.preserve p basinStepExec Inv _ c
    ⟨rfl, rfl, rfl, Int.le_refl _, Int.le_refl _, Int.le_refl _, hvalid⟩
  intro w act prior _
  obtain ⟨hw, hs, he, hpe, hke, hhd, hv⟩ := basinStep_conserves_and_dissipates w prior.2.2.2.2.2.2 act
  exact ⟨hw.trans prior.1, hs.trans prior.2.1, he.trans prior.2.2.1,
    Int.le_trans hpe prior.2.2.2.1, Int.le_trans prior.2.2.2.2.1 hke,
    Int.le_trans prior.2.2.2.2.2.1 hhd, hv⟩

/-- Exact initial 64-reach state of `cartridges/bench_v2/phase40_basin.Wrela:77-92`
    (`site7_wet = 1`). -/
def connectedBasinInit : BasinState 64 where
  bedElev := fun r => connectedBasinElev r.val
  water := fun r => if r.val % 8 == 0 then 128 else 16
  reservoir := fun _ => 0
  pore := fun _ => 16
  flightW := fun _ => 0
  flightElev := fun _ => 0
  bedSed := fun _ => 32
  suspSed := fun _ => 0
  flightS := fun _ => 0
  kineticWork := fun _ => 0
  heatDissip := fun _ => 0
  ticket := fun _ => 0
  paid := fun _ => 0

/-- Signed 32-bit overflow safety for the closed basin ledger: if initial total energy
    is `< 2^31` and all elevations are non-negative, then for every reachable state `PE`,
    `KE`, `Heat`, and `PE + KE + Heat` remain strictly inside `[0, 2^31)`. -/
theorem basin_energy_i32_safe {n : Nat} (s : BasinState n)
    (hvalid : BasinValid s) (helev : ∀ r, 0 ≤ s.bedElev r)
    (hbound : basinTotalEnergy s < 2 ^ 31) :
    0 ≤ basinPotentialEnergy s ∧ basinPotentialEnergy s < 2 ^ 31 ∧
    0 ≤ basinKineticTotal s ∧ basinKineticTotal s < 2 ^ 31 ∧
    0 ≤ basinHeatTotal s ∧ basinHeatTotal s < 2 ^ 31 ∧
    basinTotalEnergy s < 2 ^ 31 := by
  have hpe0 : 0 ≤ basinPotentialEnergy s := by
    unfold basinPotentialEnergy
    apply finSum_nonneg
    intro r
    have hv := hvalid r
    have h1 : 0 ≤ (s.water r + s.reservoir r + s.pore r) * s.bedElev r :=
      Int.mul_nonneg (by omega) (helev r)
    have h2 : 0 ≤ s.flightW r * s.flightElev r := by
      by_cases hf : s.flightW r > 0
      · have hfe := hv.2.2.2.2.2.2.2.2.2 hf
        exact Int.mul_nonneg (by omega) (by have := helev r; omega)
      · have hfz : s.flightW r = 0 := by omega
        rw [hfz]; simp
    omega
  have hke0 : 0 ≤ basinKineticTotal s := finSum_nonneg s.kineticWork (fun r => (hvalid r).2.2.2.2.2.2.2.1)
  have hhd0 : 0 ≤ basinHeatTotal s := finSum_nonneg s.heatDissip (fun r => (hvalid r).2.2.2.2.2.2.2.2.1)
  unfold basinTotalEnergy at hbound
  exact ⟨hpe0, by omega, hke0, by omega, hhd0, by omega, by unfold basinTotalEnergy; omega⟩

/-- Negative control 1 (uphill teleportation): moving `q > 0` water uphill
    (`bedElev src < bedElev dst`) with `dropWork = 0` strictly INCREASES total energy,
    violating `basin_energy_closed`. -/
def uphillTeleportStep {n : Nat} (s : BasinState n) (src dst : Fin n) (q : Int) : BasinState n :=
  { s with
    water := fun i => if i = src then s.water i - q else if i = dst then s.water i + q else s.water i }

theorem uphill_teleport_violates_energy {n : Nat} (s : BasinState n) (src dst : Fin n) (q : Int)
    (hne : src ≠ dst) (hup : s.bedElev src < s.bedElev dst) (hq : q > 0) :
    basinTotalEnergy (uphillTeleportStep s src dst q) =
      basinTotalEnergy s + q * (s.bedElev dst - s.bedElev src) ∧
    basinTotalEnergy (uphillTeleportStep s src dst q) > basinTotalEnergy s := by
  have hpe : basinPotentialEnergy (uphillTeleportStep s src dst q) =
      basinPotentialEnergy s + q * (s.bedElev dst - s.bedElev src) := by
    have hshift := pe_shift_water s src dst q hne
    have hsub : q * (s.bedElev dst - s.bedElev src) = q * s.bedElev dst - q * s.bedElev src :=
      Int.mul_sub q (s.bedElev dst) (s.bedElev src)
    unfold basinPotentialEnergy uphillTeleportStep at *
    dsimp only
    omega
  have hgain : 0 < q * (s.bedElev dst - s.bedElev src) := Int.mul_pos hq (by omega)
  have hke : basinKineticTotal (uphillTeleportStep s src dst q) = basinKineticTotal s := rfl
  have hhd : basinHeatTotal (uphillTeleportStep s src dst q) = basinHeatTotal s := rfl
  unfold basinTotalEnergy
  rw [hpe, hke, hhd]
  omega

/-- Negative control 2 (zero-work tautology rejection): dropping `q > 0` water downhill
    while crediting `0` to `KE` and `Heat` strictly DECREASES total energy, proving
    `basin_energy_closed` is non-tautological. -/
def zeroWorkDropStep {n : Nat} (s : BasinState n) (src dst : Fin n) (q : Int) : BasinState n :=
  uphillTeleportStep s src dst q

theorem zero_work_tautology_rejected {n : Nat} (s : BasinState n) (src dst : Fin n) (q : Int)
    (hne : src ≠ dst) (hdown : s.bedElev src > s.bedElev dst) (hq : q > 0) :
    basinTotalEnergy (zeroWorkDropStep s src dst q) =
      basinTotalEnergy s - q * (s.bedElev src - s.bedElev dst) ∧
    basinTotalEnergy (zeroWorkDropStep s src dst q) < basinTotalEnergy s := by
  have hpe : basinPotentialEnergy (zeroWorkDropStep s src dst q) =
      basinPotentialEnergy s - q * (s.bedElev src - s.bedElev dst) := by
    have hshift := pe_shift_water s src dst q hne
    have hsub : q * (s.bedElev src - s.bedElev dst) = q * s.bedElev src - q * s.bedElev dst :=
      Int.mul_sub q (s.bedElev src) (s.bedElev dst)
    unfold basinPotentialEnergy zeroWorkDropStep uphillTeleportStep at *
    dsimp only
    omega
  have hloss : 0 < q * (s.bedElev src - s.bedElev dst) := Int.mul_pos hq (by omega)
  have hke : basinKineticTotal (zeroWorkDropStep s src dst q) = basinKineticTotal s := rfl
  have hhd : basinHeatTotal (zeroWorkDropStep s src dst q) = basinHeatTotal s := rfl
  unfold basinTotalEnergy
  rw [hpe, hke, hhd]
  omega

/-- Concrete inhabited witness on the 64-reach `ConnectedBasin` initial state plus a live
    multi-step sequence (direct downhill drop + confluence `31 -> 48` seam launch & release). -/
theorem connectedBasin_witness :
    let s0 := connectedBasinInit
    let s1 := basinStepExec s0 (.directTransfer ⟨0, by decide⟩ ⟨1, by decide⟩ 32 4)
    let s2 := basinStepExec s1 (.seamLaunch ⟨31, by decide⟩ ⟨48, by decide⟩ 16 2)
    let s3 := basinStepExec s2 (.seamRelease ⟨48, by decide⟩)
    basinWaterTotal s0 = 2944 ∧
    basinSedTotal s0 = 2048 ∧
    basinTotalEnergy s0 < 2 ^ 31 ∧
    basinWaterTotal s3 = basinWaterTotal s0 ∧
    basinSedTotal s3 = basinSedTotal s0 ∧
    basinTotalEnergy s3 = basinTotalEnergy s0 ∧
    basinPotentialEnergy s3 < basinPotentialEnergy s0 ∧
    basinKineticTotal s3 = 144 ∧
    basinHeatTotal s3 = 432 := by
  decide

/-! ### Part 2: Committed Water-Quality & Sediment/Snag Composition Bounds (`phase40_watershed.Wrela` / M9) -/

/-- Exact integer sediment transport division bound (`phase40_watershed.Wrela:307-318`):
    the 4 outgoing face sediment splits `(mobile * qD) / liquid` never exceed `mobile ≤ load`,
    ensuring suspended sediment remains non-negative after face debit. -/
theorem sand_outflow_le_load (load water qN qE qS qW : Int)
    (hload : 0 ≤ load) (hw : 0 ≤ water)
    (hqN : 0 ≤ qN) (hqE : 0 ≤ qE) (hqS : 0 ≤ qS) (hqW : 0 ≤ qW)
    (hsum : qN + qE + qS + qW ≤ water) :
    let mobile := clampI load 0 water
    let liquid := if water > 0 then water else 1
    let sN := (mobile * qN) / liquid
    let sE := (mobile * qE) / liquid
    let sS := (mobile * qS) / liquid
    let sW := (mobile * qW) / liquid
    0 ≤ sN ∧ 0 ≤ sE ∧ 0 ≤ sS ∧ 0 ≤ sW ∧
    sN + sE + sS + sW ≤ mobile ∧ mobile ≤ load := by
  dsimp only
  obtain ⟨hm0, hmle⟩ := clampI_bounds load 0 water hw
  have hmload : clampI load 0 water ≤ load := by
    unfold clampI
    split
    · omega
    · split <;> omega
  by_cases hwp : water > 0
  · rw [ite_eq_left hwp]
    let m := clampI load 0 water
    have hm0' : 0 ≤ m := hm0
    have hdiv_le : ∀ q : Int, 0 ≤ q → (m * q) / water * water ≤ m * q := by
      intro q hq
      have hmod := Int.emod_add_mul_ediv (m * q) water
      have hr : 0 ≤ (m * q) % water := Int.emod_nonneg _ (by omega)
      rw [Int.mul_comm]
      omega
    have hN0 : 0 ≤ (m * qN) / water := Int.ediv_nonneg (Int.mul_nonneg hm0' hqN) (by omega)
    have hE0 : 0 ≤ (m * qE) / water := Int.ediv_nonneg (Int.mul_nonneg hm0' hqE) (by omega)
    have hS0 : 0 ≤ (m * qS) / water := Int.ediv_nonneg (Int.mul_nonneg hm0' hqS) (by omega)
    have hW0 : 0 ≤ (m * qW) / water := Int.ediv_nonneg (Int.mul_nonneg hm0' hqW) (by omega)
    have h1 := hdiv_le qN hqN
    have h2 := hdiv_le qE hqE
    have h3 := hdiv_le qS hqS
    have h4 := hdiv_le qW hqW
    have hsumMul : ((m * qN) / water + (m * qE) / water + (m * qS) / water + (m * qW) / water) * water ≤
        m * (qN + qE + qS + qW) := by
      rw [Int.add_mul, Int.add_mul, Int.add_mul, Int.mul_add, Int.mul_add, Int.mul_add]
      omega
    have hcap : m * (qN + qE + qS + qW) ≤ m * water :=
      Int.mul_le_mul_of_nonneg_left hsum hm0'
    have hle : (m * qN) / water + (m * qE) / water + (m * qS) / water + (m * qW) / water ≤ m := by
      by_cases hgt : (m * qN) / water + (m * qE) / water + (m * qS) / water + (m * qW) / water ≤ m
      · exact hgt
      · have hlt : m + 1 ≤ (m * qN) / water + (m * qE) / water + (m * qS) / water + (m * qW) / water := by omega
        have hmul := Int.mul_le_mul_of_nonneg_right hlt (by omega : 0 ≤ water)
        rw [Int.add_mul, Int.one_mul] at hmul
        omega
    exact ⟨hN0, hE0, hS0, hW0, hle, hmload⟩
  · have hwz : water = 0 := by omega
    have hqz : qN = 0 ∧ qE = 0 ∧ qS = 0 ∧ qW = 0 := by omega
    rcases hqz with ⟨rfl, rfl, rfl, rfl⟩
    simp [hwz, clampI]
    omega

/-- Exact sediment scour/deposition conservation (`phase40_watershed.Wrela:349-355`). -/
theorem settle_sediment_conserves_and_nonneg (suspended soil room : Int)
    (hsusp : 0 ≤ suspended) (hsoil : 0 ≤ soil) :
    let scour := clampI (clampI (room - suspended) 0 3) 0 soil
    let drop := clampI (suspended - room) 0 suspended
    let nextLoad := suspended + scour - drop
    let nextSoil := soil + drop - scour
    0 ≤ scour ∧ scour ≤ soil ∧ 0 ≤ drop ∧ drop ≤ suspended ∧
    0 ≤ nextLoad ∧ 0 ≤ nextSoil ∧
    nextLoad + nextSoil = suspended + soil := by
  dsimp only
  obtain ⟨h1, h2⟩ := clampI_bounds (clampI (room - suspended) 0 3) 0 soil hsoil
  obtain ⟨h3, h4⟩ := clampI_bounds (suspended - room) 0 suspended hsusp
  exact ⟨h1, h2, h3, h4, by omega, by omega, by omega⟩

/-- Exact `std/world_regions.Wrela:81-82, 168-172` flow speed from packed current word + flux. -/
def xMotion (word : Int) : Int := (word % 4096) - 1024
def zMotion (word : Int) : Int := ((word / 4096) % 4096) - 1024

def flowSpeed (currentWord inflow outflow : Int) : Int :=
  let vx : Int := Int.ofNat (xMotion currentWord).natAbs
  let vz : Int := Int.ofNat (zMotion currentWord).natAbs
  clampI (vx + vz + (inflow + outflow) * 2) 0 2048

/-- Exact `std/world_regions.Wrela:176-186` stagnation counter update. -/
def nextStagnation (cur water speed : Int) : Int :=
  if water ≤ 0 then 0
  else if speed ≤ 8 then clampI (cur + 1) 0 1024
  else clampI (cur - clampI (speed / 8) 1 32) 0 1024

/-- Exact `std/world_regions.Wrela:190-202` dissolved organic tannin update. -/
def nextTannin (cur water speed stagnation litter coniferDuff drownedSnag : Int) : Int :=
  if water ≤ 0 then 0
  else
    let org := litter * 4 + coniferDuff / 8 + drownedSnag * 8
    let leach := if stagnation > 0 ∧ org > 0 then clampI (1 + org / 4 + stagnation / 16) 1 16 else 0
    let flush := if speed > 12 then clampI ((speed - 12) / 8) 1 24 else 0
    clampI (cur + leach - flush) 0 255

/-- Exact `std/world_regions.Wrela:206-218` organic surface film update. -/
def nextSurfaceFilm (cur water speed stagnation tannin : Int) : Int :=
  if water ≤ 0 then 0
  else if speed ≤ 6 ∧ stagnation ≥ 4 ∧ tannin ≥ 8 then
    clampI (cur + clampI (1 + tannin / 16) 1 8) 0 255
  else
    let breakRate := if speed > 6 then clampI ((speed - 6) / 2) 4 48 else 2
    clampI (cur - breakRate) 0 255

/-- Exact `std/botany.Wrela:112-118` inundation duration counter update. -/
def nextInundation (cur water speed : Int) : Int :=
  if water > 4 ∨ (water > 2 ∧ speed > 8) then
    clampI (cur + 1 + water / 16) 0 1024
  else
    clampI (cur - 2) 0 1024

/-- Exact `std/botany.Wrela:146-156` acidic conifer duff update. -/
def nextConiferDuff (cur ownFir adjFir litter speed water : Int) : Int :=
  let drop := clampI (ownFir * 3 + adjFir / 2) 0 24
  let litterFeed := if ownFir > 0 ∨ adjFir > 0 then clampI (litter * 2) 0 12 else 0
  let wash :=
    if speed > 16 ∨ water > 16 then clampI (4 + speed / 8 + water / 16) 4 32
    else if ownFir = 0 ∧ adjFir = 0 then 2 else 0
  clampI (cur + drop + litterFeed - wash) 0 255

/-- Exact `std/botany.Wrela:164-171` exposed tree root flare index. -/
def exposedRootIndex (wood coniferDuff eroded slopeGrad : Int) : Int :=
  if wood < 2 then 0
  else clampI (wood * 6 + coniferDuff / 4 + eroded * 4 + slopeGrad / 8) 0 255

/-- Exact `phase40_watershed.Wrela:575` drowned snag update clamped by conserved `nextLitter`. -/
def nextDrownedSnag (cur drowned nextLitter : Int) : Int :=
  clampI (cur + if drowned > 0 then 1 else 0) 0 nextLitter

/-- Unified bounds & dry-zeroing theorem for all 7 M9 water-quality/ecology helpers. -/
theorem waterQuality_helpers_bounded
    (word inflow outflow curStag water curTan litter curDuff snag curFilm
     curInund ownFir adjFir wood eroded slopeGrad : Int) :
    let spd := flowSpeed word inflow outflow
    let stag := nextStagnation curStag water spd
    let duff := nextConiferDuff curDuff ownFir adjFir litter spd water
    let tan := nextTannin curTan water spd stag litter duff snag
    let film := nextSurfaceFilm curFilm water spd stag tan
    let inund := nextInundation curInund water spd
    let roots := exposedRootIndex wood duff eroded slopeGrad
    (0 ≤ spd ∧ spd ≤ 2048) ∧
    (0 ≤ stag ∧ stag ≤ 1024 ∧ (water ≤ 0 → stag = 0)) ∧
    (0 ≤ duff ∧ duff ≤ 255) ∧
    (0 ≤ tan ∧ tan ≤ 255 ∧ (water ≤ 0 → tan = 0)) ∧
    (0 ≤ film ∧ film ≤ 255 ∧ (water ≤ 0 → film = 0)) ∧
    (0 ≤ inund ∧ inund ≤ 1024) ∧
    (0 ≤ roots ∧ roots ≤ 255 ∧ (wood < 2 → roots = 0)) := by
  dsimp only
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · exact clampI_bounds _ 0 2048 (by omega)
  · unfold nextStagnation
    by_cases hw : water ≤ 0
    · simp [hw]
    · rw [ite_eq_right hw]
      split
      · obtain ⟨h1, h2⟩ := clampI_bounds _ 0 1024 (by omega)
        exact ⟨h1, h2, fun hc => absurd hc hw⟩
      · obtain ⟨h1, h2⟩ := clampI_bounds _ 0 1024 (by omega)
        exact ⟨h1, h2, fun hc => absurd hc hw⟩
  · exact clampI_bounds _ 0 255 (by omega)
  · unfold nextTannin
    by_cases hw : water ≤ 0
    · simp [hw]
    · rw [ite_eq_right hw]
      obtain ⟨h1, h2⟩ := clampI_bounds _ 0 255 (by omega)
      exact ⟨h1, h2, fun hc => absurd hc hw⟩
  · unfold nextSurfaceFilm
    by_cases hw : water ≤ 0
    · simp [hw]
    · rw [ite_eq_right hw]
      split
      · obtain ⟨h1, h2⟩ := clampI_bounds _ 0 255 (by omega)
        exact ⟨h1, h2, fun hc => absurd hc hw⟩
      · obtain ⟨h1, h2⟩ := clampI_bounds _ 0 255 (by omega)
        exact ⟨h1, h2, fun hc => absurd hc hw⟩
  · unfold nextInundation
    split
    · exact clampI_bounds _ 0 1024 (by omega)
    · exact clampI_bounds _ 0 1024 (by omega)
  · unfold exposedRootIndex
    by_cases hw : wood < 2
    · simp [hw]
    · rw [ite_eq_right hw]
      obtain ⟨h1, h2⟩ := clampI_bounds _ 0 255 (by omega)
      exact ⟨h1, h2, fun hc => absurd hc hw⟩

/-- Exact bitwise `std/world_regions.Wrela:225-244` shoreline substrate word packer/unpackers. -/
def packShoreWord (pebble mud org flag : Nat) : Nat :=
  pebble ||| (mud <<< 8) ||| (org <<< 16) ||| (flag <<< 24)

def shorePebble (w : Nat) : Nat := w &&& 255
def shoreMud (w : Nat) : Nat := (w >>> 8) &&& 255
def shoreLitter (w : Nat) : Nat := (w >>> 16) &&& 255
def shoreWetBank (w : Nat) : Nat := (w >>> 24) &&& 1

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

private theorem testBit_1 (i : Nat) : (1 : Nat).testBit i = decide (i < 1) := by
  match i with
  | 0 => decide
  | n + 1 =>
    rw [decide_eq_false (by omega)]
    exact testBit_lt_pow2 (k := 1) (by decide) (by omega)

/-- Exact bitwise round-trip and non-aliasing theorem for `pack_shore_grade`
    (`std/world_regions.Wrela:225-244`), plus signed 32-bit safety (`< 2^25`). -/
theorem packShoreGrade_roundtrip (pebble mud org flag : Nat)
    (hp : pebble < 256) (hm : mud < 256) (ho : org < 256) (hf : flag < 2) :
    let w := packShoreWord pebble mud org flag
    shorePebble w = pebble ∧
    shoreMud w = mud ∧
    shoreLitter w = org ∧
    shoreWetBank w = flag ∧
    w < 2 ^ 25 := by
  dsimp only [packShoreWord, shorePebble, shoreMud, shoreLitter, shoreWetBank]
  have hp8 : pebble < 2 ^ 8 := hp
  have hm8 : mud < 2 ^ 8 := hm
  have ho8 : org < 2 ^ 8 := ho
  have hf1 : flag < 2 ^ 1 := hf
  refine ⟨?_, ?_, ?_, ?_, ?_⟩
  · apply Nat.eq_of_testBit_eq; intro i
    simp only [Nat.testBit_and, Nat.testBit_or, Nat.testBit_shiftLeft, testBit_255]
    by_cases h : i < 8
    · simp [h, show ¬(8 ≤ i) by omega, show ¬(16 ≤ i) by omega, show ¬(24 ≤ i) by omega]
    · simp [h, testBit_lt_pow2 (i := i) hp8 (by omega)]
  · apply Nat.eq_of_testBit_eq; intro i
    simp only [Nat.testBit_and, Nat.testBit_shiftRight, Nat.testBit_or, Nat.testBit_shiftLeft, testBit_255]
    by_cases h : i < 8
    · have h1 : pebble.testBit (8 + i) = false := testBit_lt_pow2 (i := 8 + i) hp8 (by omega)
      simp [h, h1, show ¬(16 ≤ 8 + i) by omega, show ¬(24 ≤ 8 + i) by omega]
    · simp [h, testBit_lt_pow2 (i := i) hm8 (by omega)]
  · apply Nat.eq_of_testBit_eq; intro i
    simp only [Nat.testBit_and, Nat.testBit_shiftRight, Nat.testBit_or, Nat.testBit_shiftLeft, testBit_255]
    by_cases h : i < 8
    · have h1 : pebble.testBit (16 + i) = false := testBit_lt_pow2 (i := 16 + i) hp8 (by omega)
      have h2 : mud.testBit (16 + i - 8) = false := testBit_lt_pow2 (i := 16 + i - 8) hm8 (by omega)
      simp [h, h1, h2, show ¬(24 ≤ 16 + i) by omega]
    · simp [h, testBit_lt_pow2 (i := i) ho8 (by omega)]
  · apply Nat.eq_of_testBit_eq; intro i
    simp only [Nat.testBit_and, Nat.testBit_shiftRight, Nat.testBit_or, Nat.testBit_shiftLeft, testBit_1]
    by_cases h : i < 1
    · have h1 : pebble.testBit (24 + i) = false := testBit_lt_pow2 (i := 24 + i) hp8 (by omega)
      have h2 : mud.testBit (24 + i - 8) = false := testBit_lt_pow2 (i := 24 + i - 8) hm8 (by omega)
      have h3 : org.testBit (24 + i - 16) = false := testBit_lt_pow2 (i := 24 + i - 16) ho8 (by omega)
      simp [h, h1, h2, h3]
    · simp [h, testBit_lt_pow2 (i := i) hf1 (by omega)]
  · have hlt : ∀ a b n : Nat, a < 2 ^ n → b < 2 ^ n → (a ||| b) < 2 ^ n :=
      fun _ _ _ ha hb => Nat.or_lt_two_pow ha hb
    have hshift : ∀ a k m : Nat, a < 2 ^ k → (a <<< m) < 2 ^ (k + m) := by
      intro a k m ha
      rw [Nat.shiftLeft_eq, Nat.pow_add]
      exact Nat.mul_lt_mul_of_pos_right ha (Nat.two_pow_pos m)
    have hp25 : pebble < 2 ^ 25 := by omega
    have hm25 : (mud <<< 8) < 2 ^ 25 :=
      Nat.lt_of_lt_of_le (hshift mud 8 8 hm8) (by decide)
    have ho25 : (org <<< 16) < 2 ^ 25 :=
      Nat.lt_of_lt_of_le (hshift org 8 16 ho8) (by decide)
    have hf25 : (flag <<< 24) < 2 ^ 25 :=
      Nat.lt_of_lt_of_le (hshift flag 1 24 hf1) (by decide)
    exact hlt _ _ 25 (hlt _ _ 25 (hlt _ _ 25 hp25 hm25) ho25) hf25

/-- Committed M9 watershed cell state matching `law ecology_hydro_bounds`
    (`phase40_watershed.Wrela:665-677`). -/
structure EcologyHydroCell where
  water : Int
  load : Int
  litter : Int
  flowSpeed : Int
  stagnationTicks : Int
  suspendedSediment : Int
  dissolvedTannin : Int
  surfaceFilm : Int
  inundationTicks : Int
  drownedSnag : Int
  coniferDuff : Int
  exposedRoots : Int
  deriving Repr, DecidableEq

/-- Exact 10-clause invariant matching `phase40_watershed.Wrela:665-677` (`law ecology_hydro_bounds`). -/
def EcologyHydroInv (c : EcologyHydroCell) : Prop :=
  0 ≤ c.water ∧ 0 ≤ c.load ∧ 0 ≤ c.litter ∧
  0 ≤ c.flowSpeed ∧ c.flowSpeed ≤ 2048 ∧
  0 ≤ c.stagnationTicks ∧ c.stagnationTicks ≤ 1024 ∧
  c.suspendedSediment = c.load ∧
  0 ≤ c.dissolvedTannin ∧ c.dissolvedTannin ≤ 255 ∧
  0 ≤ c.surfaceFilm ∧ c.surfaceFilm ≤ 255 ∧
  0 ≤ c.inundationTicks ∧ c.inundationTicks ≤ 1024 ∧
  0 ≤ c.drownedSnag ∧ c.drownedSnag ≤ c.litter ∧
  0 ≤ c.coniferDuff ∧ c.coniferDuff ≤ 255 ∧
  0 ≤ c.exposedRoots ∧ c.exposedRoots ≤ 255 ∧
  (c.water = 0 → c.stagnationTicks = 0 ∧ c.dissolvedTannin = 0 ∧ c.surfaceFilm = 0)

/-- Per-tick committed inputs from the hydrology/succession passes feeding M9 cell columns. -/
structure EcologyHydroInputs where
  nextWater : Int
  nextLoad : Int
  currentWord : Int
  inflow : Int
  outflow : Int
  ownFir : Int
  adjFir : Int
  wood : Int
  eroded : Int
  slopeGrad : Int
  spent : Int
  drowned : Int
  release : Int
  deriving Repr, DecidableEq

/-- Exact M9 cell transition refining `phase40_watershed.Wrela:422-445, 573-575, 614`. -/
def ecologyHydroStep (c : EcologyHydroCell) (inp : EcologyHydroInputs) : EcologyHydroCell :=
  let w := max 0 inp.nextWater
  let ld := max 0 inp.nextLoad
  let spd := flowSpeed inp.currentWord inp.inflow inp.outflow
  let stag := nextStagnation c.stagnationTicks w spd
  let duff := nextConiferDuff c.coniferDuff inp.ownFir inp.adjFir c.litter spd w
  let tan := nextTannin c.dissolvedTannin w spd stag c.litter duff c.drownedSnag
  let film := nextSurfaceFilm c.surfaceFilm w spd stag tan
  let inund := nextInundation c.inundationTicks w spd
  let rel := if c.litter > 0 ∧ inp.release = 1 then 1 else 0
  let nLit := c.litter + (if inp.spent > 0 then 1 else 0) - rel
  let snag := nextDrownedSnag c.drownedSnag inp.drowned nLit
  let roots := exposedRootIndex inp.wood duff inp.eroded inp.slopeGrad
  { water := w
    load := ld
    litter := nLit
    flowSpeed := spd
    stagnationTicks := stag
    suspendedSediment := ld
    dissolvedTannin := tan
    surfaceFilm := film
    inundationTicks := inund
    drownedSnag := snag
    coniferDuff := duff
    exposedRoots := roots }

/-- Single-step M9 closure: `ecologyHydroStep` preserves the entire 10-clause
    `law ecology_hydro_bounds` invariant unconditionally whenever `c.litter ≥ 0`. -/
theorem ecologyHydroStep_preserves_bounds (c : EcologyHydroCell) (inp : EcologyHydroInputs)
    (hlit : 0 ≤ c.litter) :
    EcologyHydroInv (ecologyHydroStep c inp) := by
  unfold ecologyHydroStep EcologyHydroInv nextDrownedSnag
  dsimp only
  have hw0 : 0 ≤ max 0 inp.nextWater := by omega
  have hld0 : 0 ≤ max 0 inp.nextLoad := by omega
  have hlit0 : 0 ≤ (c.litter + if inp.spent > 0 then 1 else 0) -
      (if c.litter > 0 ∧ inp.release = 1 then 1 else 0) := by
    split <;> split <;> omega
  obtain ⟨⟨hspd0, hspd1⟩, ⟨hstag0, hstag1, hstagDry⟩, ⟨hduff0, hduff1⟩,
          ⟨htan0, htan1, htanDry⟩, ⟨hfilm0, hfilm1, hfilmDry⟩,
          ⟨hin0, hin1⟩, ⟨hroot0, hroot1, _⟩⟩ :=
    waterQuality_helpers_bounded inp.currentWord inp.inflow inp.outflow c.stagnationTicks
      (max 0 inp.nextWater) c.dissolvedTannin c.litter c.coniferDuff c.drownedSnag c.surfaceFilm
      c.inundationTicks inp.ownFir inp.adjFir inp.wood inp.eroded inp.slopeGrad
  obtain ⟨hsnag0, hsnag1⟩ := clampI_bounds (c.drownedSnag + if inp.drowned > 0 then 1 else 0) 0
    ((c.litter + if inp.spent > 0 then 1 else 0) - if c.litter > 0 ∧ inp.release = 1 then 1 else 0)
    hlit0
  refine ⟨hw0, hld0, hlit0, hspd0, hspd1, hstag0, hstag1, rfl,
          htan0, htan1, hfilm0, hfilm1, hin0, hin1, hsnag0, hsnag1,
          hduff0, hduff1, hroot0, hroot1, ?_⟩
  intro hdry
  have hle : max 0 inp.nextWater ≤ 0 := by omega
  exact ⟨hstagDry hle, htanDry hle, hfilmDry hle⟩

/-- History lift via `History.preserve`: `EcologyHydroInv` holds at every prefix of an
    arbitrary multi-step `History.advance` execution. -/
theorem ecologyHydro_history_bounds {D F R : Type}
    (p : Policy EcologyHydroCell D F R) (cur : Cursor EcologyHydroCell D F R)
    (hinit : EcologyHydroInv cur.state.world) (inps : List EcologyHydroInputs) :
    EcologyHydroInv (History.advance p ecologyHydroStep cur inps).state.world := by
  apply History.preserve p ecologyHydroStep EcologyHydroInv _ cur hinit
  intro w inp prior _
  exact ecologyHydroStep_preserves_bounds w inp prior.2.2.1

/-- Negative control 3 (dry-cell non-leak): a valid step on a dry cell (`nextWater ≤ 0`)
    zeros `stagnation_ticks`, `dissolved_tannin`, and `surface_film`, whereas omitting
    the dry-out reset gate violates `EcologyHydroInv`. -/
def leakyDryStep (c : EcologyHydroCell) : EcologyHydroCell :=
  { c with water := 0 }

theorem dry_cell_nonleak_and_rejection :
    let wetCell : EcologyHydroCell :=
      ⟨16, 4, 2, 4, 20, 4, 45, 18, 12, 1, 30, 10⟩
    let dryInp : EcologyHydroInputs := ⟨0, 4, 4195328, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0⟩
    let clean := ecologyHydroStep wetCell dryInp
    let leaky := leakyDryStep wetCell
    EcologyHydroInv wetCell ∧
    EcologyHydroInv clean ∧
    clean.stagnationTicks = 0 ∧ clean.dissolvedTannin = 0 ∧ clean.surfaceFilm = 0 ∧
    ¬ EcologyHydroInv leaky := by
  dsimp only
  refine ⟨?_, ?_, rfl, rfl, rfl, ?_⟩
  · unfold EcologyHydroInv; dsimp only; omega
  · exact ecologyHydroStep_preserves_bounds _ _ (by decide)
  · unfold EcologyHydroInv leakyDryStep; dsimp only; omega

/-- Negative control 4 (unclamped snag leak): when litter decays (`release = 1`, dropping
    `litter` from `1` to `0`), an unclamped `drowned_snag` (`1 > 0`) violates
    `drowned_snag ≤ litter` in `EcologyHydroInv`, whereas `ecologyHydroStep` clamps it to `0`. -/
def unclampedSnagStep (c : EcologyHydroCell) (inp : EcologyHydroInputs) : EcologyHydroCell :=
  let next := ecologyHydroStep c inp
  { next with drownedSnag := c.drownedSnag + (if inp.drowned > 0 then 1 else 0) }

theorem unclamped_snag_leak_rejected :
    let c : EcologyHydroCell := ⟨12, 0, 1, 2, 10, 0, 20, 5, 8, 1, 0, 0⟩
    let decayInp : EcologyHydroInputs := ⟨12, 0, 4195328, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1⟩
    let clean := ecologyHydroStep c decayInp
    let leaked := unclampedSnagStep c decayInp
    EcologyHydroInv c ∧
    EcologyHydroInv clean ∧ clean.litter = 0 ∧ clean.drownedSnag = 0 ∧
    leaked.litter = 0 ∧ leaked.drownedSnag = 1 ∧
    ¬ EcologyHydroInv leaked := by
  dsimp only
  refine ⟨?_, ?_, rfl, rfl, rfl, rfl, ?_⟩
  · unfold EcologyHydroInv; dsimp only; omega
  · exact ecologyHydroStep_preserves_bounds _ _ (by decide)
  · unfold EcologyHydroInv unclampedSnagStep ecologyHydroStep; dsimp only; omega

/-- Negative control 5 (phantom sediment leak): injecting `+1` into `suspended_sediment`
    without debiting `soil` or `load` violates both `EcologyHydroInv` (`suspended_sediment = load`)
    and cell-level `soil + suspended_sediment` conservation. -/
theorem sediment_phantom_leak_rejected :
    let c : EcologyHydroCell := ⟨24, 6, 2, 10, 0, 6, 0, 0, 0, 0, 0, 0⟩
    let soil : Int := 192
    let phantom : EcologyHydroCell := { c with suspendedSediment := c.suspendedSediment + 1 }
    EcologyHydroInv c ∧
    ¬ EcologyHydroInv phantom ∧
    soil + phantom.suspendedSediment ≠ soil + c.load := by
  dsimp only
  refine ⟨?_, ?_, by decide⟩
  · unfold EcologyHydroInv; dsimp only; omega
  · unfold EcologyHydroInv; dsimp only; omega

/-! ### Part 3: Unique Ownership & Once-Only Face Exchange Across Directed Edges (W1–W6) -/

/-- Directed cell-to-cell edge in a 3D multi-region chart. -/
structure DirectedCellEdge where
  src : CellCoord
  dst : CellCoord
  deriving Repr, DecidableEq

/-- Canonical owner pair `(ownerOf k src, ownerOf k dst)` for a directed face edge. -/
def edgeOwnerPair (k : Int) (e : DirectedCellEdge) : PageCoord × PageCoord :=
  (ownerOf k e.src, ownerOf k e.dst)

/-- W1–W3 unique directed-edge ownership: lifting `RegionPartition.unique_ownership`,
    every directed cell edge `(src, dst)` belongs to a unique `(srcPage, dstPage)` owner
    pair, and no distinct owner pair can simultaneously claim the edge. -/
theorem directed_edge_unique_owner (k : Int) (pos : 0 < k) (e : DirectedCellEdge) :
    (Owns k (edgeOwnerPair k e).1 e.src ∧ Owns k (edgeOwnerPair k e).2 e.dst) ∧
    ∀ p q : PageCoord, Owns k p e.src ∧ Owns k q e.dst → (p, q) = edgeOwnerPair k e := by
  obtain ⟨hsOwn, hsUniq⟩ := unique_ownership k pos e.src
  obtain ⟨hdOwn, hdUniq⟩ := unique_ownership k pos e.dst
  refine ⟨⟨hsOwn, hdOwn⟩, ?_⟩
  intro p q ⟨hp, hq⟩
  rw [hsUniq p hp, hdUniq q hq]
  rfl

/-- Simultaneous directed-edge face-pair exchange: each directed edge `(u, v)` debits
    `f u v` from `u` ONCE and credits `f u v` to `v` ONCE. -/
def faceExchangeStep {n : Nat} (stock : Fin n → Int) (f : Fin n → Fin n → Int) : Fin n → Int :=
  fun u => stock u - finSum (fun v => f u v) + finSum (fun v => f v u)

/-- Exact mass conservation & nonnegativity for any directed-edge face-pair exchange:
    every directed edge `(u, v)` is debited once from `u` and credited once to `v`,
    preserving nonnegativity and exact global stock sum. -/
theorem paired_face_exchange_conserves {n : Nat} (stock : Fin n → Int) (f : Fin n → Fin n → Int)
    (hf0 : ∀ u v, 0 ≤ f u v)
    (hcap : ∀ u, finSum (fun v => f u v) ≤ stock u) :
    (∀ u, 0 ≤ faceExchangeStep stock f u) ∧
    finSum (faceExchangeStep stock f) = finSum stock := by
  refine ⟨?_, ?_⟩
  · intro u
    unfold faceExchangeStep
    have hin : 0 ≤ finSum (fun v => f v u) := finSum_nonneg _ (fun v => hf0 v u)
    have hout := hcap u
    omega
  · unfold faceExchangeStep
    rw [finSum_add, finSum_sub, finSum_swap f]
    omega

/-- 2D `W × H` grid 4-neighbor face flux table (refining `phase40_watershed.Wrela:291-356`
    where each cell stores accepted outgoing transfers `outN/E/S/W` and gathers opposite
    neighbor faces `inN/E/S/W` with zero flux across the outer boundary). -/
structure GridFlux (W H : Nat) where
  outN : Fin (W * H) → Int
  outE : Fin (W * H) → Int
  outS : Fin (W * H) → Int
  outW : Fin (W * H) → Int

/-- Embed 2D 4-neighbor face transfers into a directed transfer matrix on `Fin (W * H)`.
    Interior faces pair `(x, z) <-> (x, z - 1)` (N/S) and `(x, z) <-> (x + 1, z)` (E/W);
    outer boundary faces carry zero flux. -/
def gridFluxMatrix {W H : Nat} (g : GridFlux W H) (u v : Fin (W * H)) : Int :=
  let ux := u.val % W
  let uz := u.val / W
  let vx := v.val % W
  let vz := v.val / W
  if uz > 0 ∧ vx = ux ∧ vz + 1 = uz then g.outN u
  else if ux + 1 < W ∧ vx = ux + 1 ∧ vz = uz then g.outE u
  else if uz + 1 < H ∧ vx = ux ∧ vz = uz + 1 then g.outS u
  else if ux > 0 ∧ vx + 1 = ux ∧ vz = uz then g.outW u
  else 0

/-- 2D 4-neighbor face-pairing refinement (`VERIFICATION_BACKLOG.md:59` / `phase40_watershed.Wrela`):
    any non-negative 4-neighbor face flux table whose outgoing sum per cell does not exceed
    local stock refines `faceExchangeStep` via `gridFluxMatrix` and conserves total mass
    exactly with zero outer-boundary leakage. -/
theorem grid2d_face_pairing_exact {W H : Nat} (stock : Fin (W * H) → Int) (g : GridFlux W H)
    (hN0 : ∀ u, 0 ≤ g.outN u) (hE0 : ∀ u, 0 ≤ g.outE u)
    (hS0 : ∀ u, 0 ≤ g.outS u) (hW0 : ∀ u, 0 ≤ g.outW u)
    (hcap : ∀ u, finSum (fun v => gridFluxMatrix g u v) ≤ stock u) :
    (∀ u, 0 ≤ faceExchangeStep stock (gridFluxMatrix g) u) ∧
    finSum (faceExchangeStep stock (gridFluxMatrix g)) = finSum stock := by
  apply paired_face_exchange_conserves stock (gridFluxMatrix g)
  · intro u v
    unfold gridFluxMatrix
    dsimp only
    split
    · exact hN0 u
    · split
      · exact hE0 u
      · split
        · exact hS0 u
        · split
          · exact hW0 u
          · exact Int.le_refl 0
  · exact hcap

/-- Exact `std/world_regions.Wrela:142-144` once-only ticketed receipt function. -/
def worldRegionsReceipt (units sequence consumed due now : Int) : Int :=
  if sequence = consumed + 1 ∧ due = now then units else 0

/-- Exact once-only receipt theorem matching `phase40_basin.Wrela:195-201`:
    1. Valid ticket (`sequence = consumed + 1 ∧ due = now`) delivers `units`.
    2. Updating `nextPaid := sequence` forces immediate replay (`dup`) to equal `0`.
    3. Any stale ticket (`sequence ≠ consumed + 1`) or wrong tick (`due ≠ now`) returns `0`. -/
theorem worldRegionsReceipt_once_only (units sequence consumed due now : Int) :
    (sequence = consumed + 1 ∧ due = now →
      worldRegionsReceipt units sequence consumed due now = units ∧
      worldRegionsReceipt units sequence sequence due now = 0) ∧
    (sequence ≠ consumed + 1 ∨ due ≠ now →
      worldRegionsReceipt units sequence consumed due now = 0) := by
  unfold worldRegionsReceipt
  constructor
  · intro h
    refine ⟨ite_eq_left h, ite_eq_right (by omega)⟩
  · intro h
    exact ite_eq_right (by omega)

/-- Multi-edge ticketed flight graph for W3/W5 once-only cross-seam delivery. -/
structure EdgeFlightGraph (n : Nat) where
  stock : Fin n → Int
  flight : Fin n → Int
  ticket : Fin n → Int
  paid : Fin n → Int
  due : Fin n → Int

def edgeFlightTotal {n : Nat} (g : EdgeFlightGraph n) : Int :=
  finSum (fun i => g.stock i + g.flight i)

def EdgeFlightValid {n : Nat} (g : EdgeFlightGraph n) : Prop :=
  ∀ i : Fin n, 0 ≤ g.stock i ∧ 0 ≤ g.flight i ∧
    (g.flight i > 0 → g.ticket i = g.paid i + 1)

inductive EdgeFlightAction (n : Nat) where
  | launch (src dst : Fin n) (units delay : Int)
  | tick (dst : Fin n)
  | deliver (dst : Fin n) (now : Int)

def edgeFlightStep {n : Nat} (g : EdgeFlightGraph n) : EdgeFlightAction n → EdgeFlightGraph n
  | .launch src dst units delay =>
    if src ≠ dst ∧ g.flight dst = 0 ∧ g.ticket dst = g.paid dst ∧
       0 < units ∧ units ≤ g.stock src ∧ 1 ≤ delay then
      { stock := fun i => if i = src then g.stock i - units else g.stock i
        flight := fun i => if i = dst then units else g.flight i
        ticket := fun i => if i = dst then g.ticket i + 1 else g.ticket i
        paid := g.paid
        due := fun i => if i = dst then delay else g.due i }
    else g
  | .tick dst =>
    { g with due := fun i => if i = dst ∧ g.flight i > 0 ∧ g.due i > 1 then g.due i - 1 else g.due i }
  | .deliver dst now =>
    let rel := worldRegionsReceipt (g.flight dst) (g.ticket dst) (g.paid dst) (g.due dst) now
    if rel > 0 then
      { stock := fun i => if i = dst then g.stock i + rel else g.stock i
        flight := fun i => if i = dst then g.flight i - rel else g.flight i
        ticket := g.ticket
        paid := fun i => if i = dst then g.ticket i else g.paid i
        due := fun i => if i = dst then 0 else g.due i }
    else g

private theorem edgeFlightStep_safe {n : Nat} (g : EdgeFlightGraph n)
    (hv : EdgeFlightValid g) (a : EdgeFlightAction n) :
    EdgeFlightValid (edgeFlightStep g a) ∧
    edgeFlightTotal (edgeFlightStep g a) = edgeFlightTotal g := by
  cases a with
  | launch src dst units delay =>
    dsimp only [edgeFlightStep]
    split
    · rename_i hadm
      obtain ⟨hne, hfz, htp, hu0, hule, _⟩ := hadm
      refine ⟨?_, ?_⟩
      · intro i; have hi := hv i
        by_cases h1 : i = src
        · rcases h1 with rfl; simp [hne]; omega
        · by_cases h2 : i = dst
          · rcases h2 with rfl; simp [h1]; omega
          · simp [h1, h2]; exact hi
      · unfold edgeFlightTotal
        have hstep : (fun i =>
            (if i = src then g.stock i - units else g.stock i) +
            (if i = dst then units else g.flight i)) =
            (fun i => if i = src then (g.stock src + g.flight src) - units
              else if i = dst then (g.stock dst + g.flight dst) + units
              else g.stock i + g.flight i) := by
          funext i; by_cases h1 : i = src
          · rcases h1 with rfl; simp [hne]; omega
          · by_cases h2 : i = dst
            · rcases h2 with rfl; simp [h1, hfz]
            · simp [h1, h2]
        rw [hstep, finSum_update2 _ hne]
        omega
    · exact ⟨hv, rfl⟩
  | tick dst =>
    exact ⟨hv, rfl⟩
  | deliver dst now =>
    dsimp only [edgeFlightStep]
    let rel := worldRegionsReceipt (g.flight dst) (g.ticket dst) (g.paid dst) (g.due dst) now
    split
    · rename_i hrel
      have hcond : g.ticket dst = g.paid dst + 1 ∧ g.due dst = now := by
        by_cases hc : g.ticket dst = g.paid dst + 1 ∧ g.due dst = now
        · exact hc
        · have hzero : rel = 0 := by
            dsimp only [rel]; unfold worldRegionsReceipt; exact ite_eq_right hc
          omega
      have hrelEq : rel = g.flight dst := by
        dsimp only [rel]; unfold worldRegionsReceipt; exact ite_eq_left hcond
      dsimp only [rel] at hrel hrelEq
      refine ⟨?_, ?_⟩
      · intro i; have hi := hv i
        by_cases h : i = dst
        · rcases h with rfl; simp only [↓reduceIte]; omega
        · simp [h]; exact hi
      · unfold edgeFlightTotal
        apply listIntSum_map_congr; intro i _
        by_cases h : i = dst
        · rcases h with rfl; simp; omega
        · simp [h]
    · exact ⟨hv, rfl⟩

/-- Once-only idempotence & multi-step `History.advance` conservation for cross-seam
    ticketed edge flights (`W3/W5`): repeating any delivery immediately is a strict no-op,
    and arbitrary launch/tick/deliver/replay schedules conserve `∑ (stock + flight)`. -/
theorem edgeFlight_history_once_only_conserves {n : Nat} {D F R : Type}
    (p : Policy (EdgeFlightGraph n) D F R) (cur : Cursor (EdgeFlightGraph n) D F R)
    (hvalid : EdgeFlightValid cur.state.world) (acts : List (EdgeFlightAction n))
    (dst : Fin n) (now : Int) :
    let final := (History.advance p edgeFlightStep cur acts).state.world
    EdgeFlightValid final ∧
    edgeFlightTotal final = edgeFlightTotal cur.state.world ∧
    edgeFlightStep (edgeFlightStep final (.deliver dst now)) (.deliver dst now) =
      edgeFlightStep final (.deliver dst now) := by
  have hpres : EdgeFlightValid (History.advance p edgeFlightStep cur acts).state.world ∧
      edgeFlightTotal (History.advance p edgeFlightStep cur acts).state.world =
      edgeFlightTotal cur.state.world := by
    apply History.preserve p edgeFlightStep
      (fun g => EdgeFlightValid g ∧ edgeFlightTotal g = edgeFlightTotal cur.state.world)
      _ cur ⟨hvalid, rfl⟩
    intro w act prior _
    obtain ⟨hv, ht⟩ := edgeFlightStep_safe w prior.1 act
    exact ⟨hv, ht.trans prior.2⟩
  refine ⟨hpres.1, hpres.2, ?_⟩
  let g := (History.advance p edgeFlightStep cur acts).state.world
  dsimp only [edgeFlightStep]
  by_cases hrel : worldRegionsReceipt (g.flight dst) (g.ticket dst) (g.paid dst) (g.due dst) now > 0
  · rw [ite_eq_left hrel]
    simp only [↓reduceIte]
    have hzero : worldRegionsReceipt
        (g.flight dst - worldRegionsReceipt (g.flight dst) (g.ticket dst) (g.paid dst) (g.due dst) now)
        (g.ticket dst) (g.ticket dst) 0 now = 0 := by
      unfold worldRegionsReceipt; exact ite_eq_right (by omega)
    rw [hzero]
    simp
  · rw [ite_eq_right hrel, ite_eq_right hrel]

/-- Negative control 6 (duplicate transfer / replayed receipt): crediting a single directed
    edge `(u, v)` with `f u v > 0` twice strictly increases total mass by `f u v > 0`. -/
def duplicateCreditStep {n : Nat} (stock : Fin n → Int) (f : Fin n → Fin n → Int)
    (u v : Fin n) : Fin n → Int :=
  fun i => faceExchangeStep stock f i + (if i = v then f u v else 0)

theorem duplicate_transfer_violates_conservation {n : Nat} (stock : Fin n → Int)
    (f : Fin n → Fin n → Int) (u v : Fin n) (hpos : f u v > 0) :
    finSum (duplicateCreditStep stock f u v) = finSum stock + f u v ∧
    finSum (duplicateCreditStep stock f u v) > finSum stock := by
  have hcons : finSum (faceExchangeStep stock f) = finSum stock := by
    unfold faceExchangeStep
    rw [finSum_add, finSum_sub, finSum_swap f]
    omega
  have hdup : finSum (duplicateCreditStep stock f u v) =
      finSum (faceExchangeStep stock f) + f u v := by
    unfold duplicateCreditStep
    rw [finSum_add]
    have hdelta : finSum (fun i => if i = v then f u v else 0) = f u v := by
      have hupd := finSum_update (fun _ : Fin n => (0 : Int)) v (f u v)
      have hz : finSum (fun _ : Fin n => (0 : Int)) = 0 := listIntSum_map_zero _
      omega
    omega
  omega

/-- Negative control 7 (double debit / overlapping ownership): debiting a directed edge
    `(u, v)` with `f u v > 0` from `u` twice strictly decreases total mass by `f u v > 0`. -/
def doubleDebitStep {n : Nat} (stock : Fin n → Int) (f : Fin n → Fin n → Int)
    (u v : Fin n) : Fin n → Int :=
  fun i => faceExchangeStep stock f i - (if i = u then f u v else 0)

theorem double_debit_violates_conservation {n : Nat} (stock : Fin n → Int)
    (f : Fin n → Fin n → Int) (u v : Fin n) (hpos : f u v > 0) :
    finSum (doubleDebitStep stock f u v) = finSum stock - f u v ∧
    finSum (doubleDebitStep stock f u v) < finSum stock := by
  have hcons : finSum (faceExchangeStep stock f) = finSum stock := by
    unfold faceExchangeStep
    rw [finSum_add, finSum_sub, finSum_swap f]
    omega
  have hdeb : finSum (doubleDebitStep stock f u v) =
      finSum (faceExchangeStep stock f) - f u v := by
    unfold doubleDebitStep
    rw [finSum_sub]
    have hdelta : finSum (fun i => if i = u then f u v else 0) = f u v := by
      have hupd := finSum_update (fun _ : Fin n => (0 : Int)) u (f u v)
      have hz : finSum (fun _ : Fin n => (0 : Int)) = 0 := listIntSum_map_zero _
      omega
    omega
  omega

end WrelaVerify.HydrologyEnergyClosure
