/- S3 multi-cell conservation & ledger lift:
   1. General stoichiometric matrix `S = B - A` (`C * S = 0`), gross reactant
      reservation `A * x <= n`, catalyst availability, output capacity, width
      bounds (`< 2^31`), element/mass conservation, first law, and cycle test.
   2. 9-term total energy ledger (`EnergyStores`) satisfying
      `final + exported = initial + imported`.
   3. Multi-cell spatial + reaction + conduction + boundary lift into
      `History.Segment`, plus refinement from `WrelaVerify.S3.Sequence`.
   4. Concrete counterexample proofs: 32-bit wrap, unfunded endothermic heat,
      empty-store reverse-reaction pair, missing catalyst, and overfull receiver,
      plus an inhabited multi-cell `History.Segment` witness.

   ZERO forbidden TCB tokens. -/
import WrelaVerify.ConservationLedger
import WrelaVerify.ConductionStability
import WrelaVerify.Apportion
import WrelaVerify.HistoryRun
import WrelaVerify.HistoryExchange

namespace WrelaVerify.LedgerLift
open WrelaVerify.ConductionStability WrelaVerify.History

/-! ## 1. Finite-Sum Algebra Helpers over `Int` -/

private theorem sum_map_add {α : Type} (xs : List α) (f g : α → Int) :
    (xs.map (fun x => f x + g x)).sum = (xs.map f).sum + (xs.map g).sum := by
  induction xs with
  | nil => simp
  | cons x xs ih => simp only [List.map_cons, List.sum_cons, ih]; omega

private theorem sum_map_sub {α : Type} (xs : List α) (f g : α → Int) :
    (xs.map (fun x => f x - g x)).sum = (xs.map f).sum - (xs.map g).sum := by
  induction xs with
  | nil => simp
  | cons x xs ih => simp only [List.map_cons, List.sum_cons, ih]; omega

private theorem sum_map_mul_left {α : Type} (xs : List α) (c : Int) (f : α → Int) :
    (xs.map (fun x => c * f x)).sum = c * (xs.map f).sum := by
  induction xs with
  | nil => simp
  | cons x xs ih => simp only [List.map_cons, List.sum_cons, ih, Int.mul_add]

private theorem sum_map_mul_right {α : Type} (xs : List α) (f : α → Int) (c : Int) :
    (xs.map (fun x => f x * c)).sum = (xs.map f).sum * c := by
  induction xs with
  | nil => simp
  | cons x xs ih => simp only [List.map_cons, List.sum_cons, ih, Int.add_mul]

private theorem sum_map_neg {α : Type} (xs : List α) (f : α → Int) :
    (xs.map (fun x => -(f x))).sum = -((xs.map f).sum) := by
  induction xs with
  | nil => simp
  | cons x xs ih => simp only [List.map_cons, List.sum_cons, ih]; omega

private theorem sum_map_eq_zero {α : Type} (xs : List α) (f : α → Int)
    (h : ∀ x ∈ xs, f x = 0) : (xs.map f).sum = 0 := by
  induction xs with
  | nil => rfl
  | cons x xs ih =>
    simp only [List.map_cons, List.sum_cons, h x (by simp)]
    rw [Int.zero_add]
    exact ih (fun y hy => h y (by simp [hy]))

private theorem sum_map_nonneg {α : Type} (xs : List α) (f : α → Int)
    (h : ∀ x ∈ xs, 0 ≤ f x) : 0 ≤ (xs.map f).sum := by
  induction xs with
  | nil => simp
  | cons x xs ih =>
    simp only [List.map_cons, List.sum_cons]
    have hx := h x (by simp)
    have hr := ih (fun y hy => h y (by simp [hy]))
    omega

private theorem sum_map_swap {α β : Type} (xs : List α) (ys : List β) (f : α → β → Int) :
    (xs.map (fun x => (ys.map (fun y => f x y)).sum)).sum =
    (ys.map (fun y => (xs.map (fun x => f x y)).sum)).sum := by
  induction xs with
  | nil =>
    simp only [List.map_nil, List.sum_nil]
    exact (sum_map_eq_zero ys _ (fun _ _ => rfl)).symm
  | cons x xs ih =>
    simp only [List.map_cons, List.sum_cons]
    rw [ih, ← sum_map_add]

private theorem sum_indicator_nodup {α : Type} [DecidableEq α] (xs : List α)
    (hnodup : xs.Nodup) (target : α) (hmem : target ∈ xs) (v : Int) :
    (xs.map (fun x => if target = x then v else 0)).sum = v := by
  induction xs with
  | nil => simp at hmem
  | cons x xs ih =>
    simp only [List.nodup_cons] at hnodup
    simp only [List.map_cons, List.sum_cons]
    by_cases heq : target = x
    · subst heq
      rw [ite_eq_left rfl]
      have hz : (xs.map (fun y => if target = y then v else 0)).sum = 0 := by
        apply sum_map_eq_zero
        intro y hy
        have hne : target ≠ y := fun eq => hnodup.1 (eq ▸ hy)
        simp [hne]
      omega
    · rw [ite_eq_right heq, Int.zero_add]
      have hm : target ∈ xs := by
        rcases List.mem_cons.mp hmem with rfl | htail
        · exact False.elim (heq rfl)
        · exact htail
      exact ih hnodup.2 hm

private theorem sum_update_nodup {α : Type} [DecidableEq α] (xs : List α)
    (hnodup : xs.Nodup) (target : α) (hmem : target ∈ xs) (f : α → Int) (v : Int) :
    (xs.map (fun x => if x = target then v else f x)).sum =
      (xs.map f).sum - f target + v := by
  have hdiff : ∀ x : α, (if x = target then v else f x) =
      f x + (if target = x then v - f target else 0) := by
    intro x
    by_cases h : x = target
    · subst h; simp; omega
    · have h' : target ≠ x := fun eq => h eq.symm
      simp [h, h']
  simp only [hdiff]
  rw [sum_map_add, sum_indicator_nodup xs hnodup target hmem (v - f target)]
  omega

/-! ## 2. General Stoichiometric Matrix `S = B - A` (`C * S = 0`) -/

structure StoichSystem (nElems nSpecies nRxns : Nat) where
  C : Fin nElems → Fin nSpecies → Nat
  A : Fin nSpecies → Fin nRxns → Nat
  B : Fin nSpecies → Fin nRxns → Nat
  Cat : Fin nSpecies → Fin nRxns → Nat
  chemE : Fin nSpecies → Int
  massW : Fin nElems → Nat

namespace StoichSystem

variable {E M R : Nat}

/-- Net stoichiometric entry `S_{i,r} = B_{i,r} - A_{i,r}`. -/
def S (sys : StoichSystem E M R) (i : Fin M) (r : Fin R) : Int :=
  (sys.B i r : Int) - (sys.A i r : Int)

/-- Elemental conservation condition `C * S = 0`. -/
def Balanced (sys : StoichSystem E M R) : Prop :=
  ∀ (e : Fin E) (r : Fin R),
    ((List.finRange M).map (fun i => (sys.C e i : Int) * sys.S i r)).sum = 0

instance (sys : StoichSystem E M R) : Decidable sys.Balanced := by
  unfold Balanced; infer_instance

def grossConsumed (sys : StoichSystem E M R) (x : Fin R → Nat) (i : Fin M) : Int :=
  ((List.finRange R).map (fun r => (sys.A i r : Int) * (x r : Int))).sum

def grossProduced (sys : StoichSystem E M R) (x : Fin R → Nat) (i : Fin M) : Int :=
  ((List.finRange R).map (fun r => (sys.B i r : Int) * (x r : Int))).sum

def netChange (sys : StoichSystem E M R) (x : Fin R → Nat) (i : Fin M) : Int :=
  ((List.finRange R).map (fun r => sys.S i r * (x r : Int))).sum

def react (sys : StoichSystem E M R) (n : Fin M → Int) (x : Fin R → Nat) (i : Fin M) : Int :=
  n i + sys.netChange x i

def elemCount (sys : StoichSystem E M R) (n : Fin M → Int) (e : Fin E) : Int :=
  ((List.finRange M).map (fun i => (sys.C e i : Int) * n i)).sum

def totalMass (sys : StoichSystem E M R) (n : Fin M → Int) : Int :=
  ((List.finRange E).map (fun e => (sys.massW e : Int) * sys.elemCount n e)).sum

def chemEnergy (sys : StoichSystem E M R) (n : Fin M → Int) : Int :=
  ((List.finRange M).map (fun i => sys.chemE i * n i)).sum

/-- Heat released per unit extent of reaction `r`: `q_r = - (S^T e)_r`. -/
def rxnHeat (sys : StoichSystem E M R) (r : Fin R) : Int :=
  - ((List.finRange M).map (fun i => sys.S i r * sys.chemE i)).sum

def totalRxnHeat (sys : StoichSystem E M R) (x : Fin R → Nat) : Int :=
  ((List.finRange R).map (fun r => sys.rxnHeat r * (x r : Int))).sum

theorem netChange_eq_produced_sub_consumed (sys : StoichSystem E M R)
    (x : Fin R → Nat) (i : Fin M) :
    sys.netChange x i = sys.grossProduced x i - sys.grossConsumed x i := by
  unfold netChange grossProduced grossConsumed S
  have h : ∀ r : Fin R, ((sys.B i r : Int) - (sys.A i r : Int)) * (x r : Int) =
      (sys.B i r : Int) * (x r : Int) - (sys.A i r : Int) * (x r : Int) :=
    fun r => Int.sub_mul _ _ _
  simp only [h]
  exact sum_map_sub (List.finRange R) _ _

theorem grossConsumed_nonneg (sys : StoichSystem E M R) (x : Fin R → Nat) (i : Fin M) :
    0 ≤ sys.grossConsumed x i := by
  unfold grossConsumed
  apply sum_map_nonneg
  intro r _
  exact Int.mul_nonneg (by omega) (by omega)

theorem grossProduced_nonneg (sys : StoichSystem E M R) (x : Fin R → Nat) (i : Fin M) :
    0 ≤ sys.grossProduced x i := by
  unfold grossProduced
  apply sum_map_nonneg
  intro r _
  exact Int.mul_nonneg (by omega) (by omega)

/-- S3 gross/catalyst/capacity/width/energy reservation before committing a reaction pass. -/
def RxnReserved (sys : StoichSystem E M R) (cap : Fin M → Int)
    (n : Fin M → Int) (thermal : Int) (x : Fin R → Nat) : Prop :=
  (∀ i, 0 ≤ n i) ∧
  (∀ i, sys.grossConsumed x i ≤ n i) ∧
  (∀ r, 0 < x r → ∀ i, (sys.Cat i r : Int) ≤ n i) ∧
  (∀ i, n i + sys.grossProduced x i ≤ cap i) ∧
  (∀ i, cap i < 2 ^ 31) ∧
  0 ≤ thermal ∧
  0 ≤ thermal + sys.totalRxnHeat x

instance (sys : StoichSystem E M R) (cap : Fin M → Int)
    (n : Fin M → Int) (thermal : Int) (x : Fin R → Nat) :
    Decidable (sys.RxnReserved cap n thermal x) := by
  unfold RxnReserved; infer_instance

theorem stoich_nonneg_and_bounded {sys : StoichSystem E M R} {cap : Fin M → Int}
    {n : Fin M → Int} {thermal : Int} {x : Fin R → Nat}
    (hres : sys.RxnReserved cap n thermal x) (i : Fin M) :
    0 ≤ sys.react n x i ∧ sys.react n x i ≤ cap i ∧ sys.react n x i < 2 ^ 31 := by
  obtain ⟨_, hgross, _, hcap, hwid, _, _⟩ := hres
  have hnet := sys.netChange_eq_produced_sub_consumed x i
  have hc0 := sys.grossConsumed_nonneg x i
  have hp0 := sys.grossProduced_nonneg x i
  have hg := hgross i
  have hc := hcap i
  have hw := hwid i
  unfold react
  omega

/-- Elemental conservation `C * n' = C * n` for any balanced stoichiometry `C * S = 0`. -/
theorem stoich_element_conserved {sys : StoichSystem E M R} (hbal : sys.Balanced)
    (n : Fin M → Int) (x : Fin R → Nat) (e : Fin E) :
    sys.elemCount (sys.react n x) e = sys.elemCount n e := by
  unfold elemCount react
  have h1 : ∀ i : Fin M, (sys.C e i : Int) * (n i + sys.netChange x i) =
      (sys.C e i : Int) * n i + (sys.C e i : Int) * sys.netChange x i :=
    fun i => Int.mul_add _ _ _
  simp only [h1]
  rw [sum_map_add]
  have hzero : ((List.finRange M).map (fun i => (sys.C e i : Int) * sys.netChange x i)).sum = 0 := by
    have h2 : ∀ i : Fin M, (sys.C e i : Int) * sys.netChange x i =
        ((List.finRange R).map (fun r => (sys.C e i : Int) * (sys.S i r * (x r : Int)))).sum :=
      fun i => (sum_map_mul_left (List.finRange R) (sys.C e i : Int) _).symm
    simp only [h2]
    rw [sum_map_swap]
    apply sum_map_eq_zero
    intro r _
    have h3 : ∀ i : Fin M, (sys.C e i : Int) * (sys.S i r * (x r : Int)) =
        ((sys.C e i : Int) * sys.S i r) * (x r : Int) :=
      fun i => (Int.mul_assoc _ _ _).symm
    simp only [h3]
    rw [sum_map_mul_right, hbal e r, Int.zero_mul]
  omega

/-- Mass conservation derived from pinned element weights under `C * S = 0`. -/
theorem stoich_mass_conserved {sys : StoichSystem E M R} (hbal : sys.Balanced)
    (n : Fin M → Int) (x : Fin R → Nat) :
    sys.totalMass (sys.react n x) = sys.totalMass n := by
  unfold totalMass
  have h : ∀ e : Fin E, (sys.massW e : Int) * sys.elemCount (sys.react n x) e =
      (sys.massW e : Int) * sys.elemCount n e := by
    intro e; rw [stoich_element_conserved hbal n x e]
  simp only [h]

/-- Exact chemical-plus-thermal first law: `e^T n' + (H + q^T x) = e^T n + H`. -/
theorem stoich_first_law (sys : StoichSystem E M R)
    (n : Fin M → Int) (thermal : Int) (x : Fin R → Nat) :
    sys.chemEnergy (sys.react n x) + (thermal + sys.totalRxnHeat x) =
      sys.chemEnergy n + thermal := by
  unfold chemEnergy react totalRxnHeat rxnHeat
  have h1 : ∀ i : Fin M, sys.chemE i * (n i + sys.netChange x i) =
      sys.chemE i * n i + sys.chemE i * sys.netChange x i :=
    fun i => Int.mul_add _ _ _
  simp only [h1]
  rw [sum_map_add]
  have hdelta : ((List.finRange M).map (fun i => sys.chemE i * sys.netChange x i)).sum =
      - ((List.finRange R).map (fun r =>
          - ((List.finRange M).map (fun i => sys.S i r * sys.chemE i)).sum * (x r : Int))).sum := by
    have hneg : ∀ r : Fin R,
        - ((List.finRange M).map (fun i => sys.S i r * sys.chemE i)).sum * (x r : Int) =
        - (((List.finRange M).map (fun i => sys.S i r * sys.chemE i)).sum * (x r : Int)) :=
      fun r => Int.neg_mul _ _
    simp only [hneg]
    rw [sum_map_neg, Int.neg_neg]
    have hL : ∀ i : Fin M, sys.chemE i * sys.netChange x i =
        ((List.finRange R).map (fun r => sys.chemE i * (sys.S i r * (x r : Int)))).sum :=
      fun i => (sum_map_mul_left (List.finRange R) (sys.chemE i) _).symm
    simp only [hL]
    rw [sum_map_swap]
    have hR : ∀ r : Fin R,
        ((List.finRange M).map (fun i => sys.chemE i * (sys.S i r * (x r : Int)))).sum =
        ((List.finRange M).map (fun i => sys.S i r * sys.chemE i)).sum * (x r : Int) := by
      intro r
      rw [← sum_map_mul_right]
      have hcomm : ∀ i : Fin M, sys.chemE i * (sys.S i r * (x r : Int)) =
          sys.S i r * sys.chemE i * (x r : Int) := fun i => by ac_rfl
      simp only [hcomm]
    simp only [hR]
  omega

/-- S3 Cycle Test: any closed reaction cycle `S * x = 0` releases zero net heat `q^T x = 0`. -/
theorem stoich_cycle_zero_heat (sys : StoichSystem E M R) (x : Fin R → Nat)
    (hcycle : ∀ i : Fin M, sys.netChange x i = 0) :
    sys.totalRxnHeat x = 0 := by
  have hlaw := sys.stoich_first_law (fun _ => 0) 0 x
  have hreact : sys.react (fun _ => 0) x = fun _ => 0 := by
    funext i; simp [react, hcycle i]
  rw [hreact] at hlaw
  omega

end StoichSystem

/-! ### Instantiation on the S3 7-Species Fixture `[CH2O, C, O2, CO2, H2O, Fe2O3, Fe]` -/

def s3FixtureC : Fin 4 → Fin 7 → Nat
  | ⟨0, _⟩, s => match s.val with | 0 => 2 | 4 => 2 | _ => 0
  | ⟨1, _⟩, s => match s.val with | 0 => 1 | 1 => 1 | 3 => 1 | _ => 0
  | ⟨2, _⟩, s => match s.val with | 0 => 1 | 2 => 2 | 3 => 2 | 4 => 1 | 5 => 3 | _ => 0
  | ⟨3, _⟩, s => match s.val with | 5 => 2 | 6 => 1 | _ => 0

def s3FixtureA : Fin 7 → Fin 4 → Nat
  -- rxn 0: burn (CH2O + O2 -> CO2 + H2O)
  -- rxn 1: char (CH2O -> C + H2O)
  -- rxn 2: reduce (3 C + 2 Fe2O3 -> 3 CO2 + 4 Fe)
  -- rxn 3: carbon (C + O2 -> CO2)
  | ⟨0, _⟩, r => match r.val with | 0 => 1 | 1 => 1 | _ => 0
  | ⟨1, _⟩, r => match r.val with | 2 => 3 | 3 => 1 | _ => 0
  | ⟨2, _⟩, r => match r.val with | 0 => 1 | 3 => 1 | _ => 0
  | ⟨5, _⟩, r => match r.val with | 2 => 2 | _ => 0
  | _, _ => 0

def s3FixtureB : Fin 7 → Fin 4 → Nat
  | ⟨1, _⟩, r => match r.val with | 1 => 1 | _ => 0
  | ⟨3, _⟩, r => match r.val with | 0 => 1 | 2 => 3 | 3 => 1 | _ => 0
  | ⟨4, _⟩, r => match r.val with | 0 => 1 | 1 => 1 | _ => 0
  | ⟨6, _⟩, r => match r.val with | 2 => 4 | _ => 0
  | _, _ => 0

def s3FixtureChemE : Fin 7 → Int
  | ⟨0, _⟩ => 80
  | ⟨1, _⟩ => 60
  | ⟨6, _⟩ => 12000
  | _ => 0

def s3FixtureMassW : Fin 4 → Nat
  | ⟨0, _⟩ => 1
  | ⟨1, _⟩ => 12
  | ⟨2, _⟩ => 16
  | ⟨3, _⟩ => 56

def s3Fixture : StoichSystem 4 7 4 where
  C := s3FixtureC
  A := s3FixtureA
  B := s3FixtureB
  Cat := fun _ _ => 0
  chemE := s3FixtureChemE
  massW := s3FixtureMassW

theorem s3Fixture_balanced : s3Fixture.Balanced := by decide

/-- Path equivalence: `char + carbon` equals `burn` in both stoichiometry and heat (`80 = 20 + 60`). -/
theorem s3Fixture_path_equivalence :
    let xBurn : Fin 4 → Nat := fun r => if r.val = 0 then 1 else 0
    let xTwo  : Fin 4 → Nat := fun r => if r.val = 1 ∨ r.val = 3 then 1 else 0
    (∀ i : Fin 7, s3Fixture.netChange xTwo i = s3Fixture.netChange xBurn i) ∧
    s3Fixture.totalRxnHeat xTwo = s3Fixture.totalRxnHeat xBurn ∧
    s3Fixture.totalRxnHeat xBurn = 80 ∧
    s3Fixture.rxnHeat ⟨2, by decide⟩ = -47820 := by
  decide

/-! ## 3. 9-Term Total Energy Ledger (`EnergyStores`) -/

/-- The nine S3 energy stores:
    `E = thermal (incl. latent) + chemical + kinetic + gravitational
       + elastic + em + acoustic + radiative + metabolic`. -/
structure EnergyStores where
  thermal : Int
  chemical : Int
  kinetic : Int
  gravitational : Int
  elastic : Int
  em : Int
  acoustic : Int
  radiative : Int
  metabolic : Int
  deriving Repr, DecidableEq, Inhabited

def EnergyStores.total (e : EnergyStores) : Int :=
  e.thermal + e.chemical + e.kinetic + e.gravitational + e.elastic +
  e.em + e.acoustic + e.radiative + e.metabolic

/-- Internal conversion from metabolic store to thermal (simulated computation cost). -/
def EnergyStores.spendMetabolic (e : EnergyStores) (cost : Int) : EnergyStores :=
  { e with metabolic := e.metabolic - cost, thermal := e.thermal + cost }

theorem EnergyStores.spendMetabolic_total (e : EnergyStores) (cost : Int) :
    (e.spendMetabolic cost).total = e.total := by
  simp only [EnergyStores.spendMetabolic, EnergyStores.total]
  omega

/-- Lift a `WrelaVerify.S3.Inventory` into a 9-term `EnergyStores`. -/
def ofS3Inventory (a : S3.Inventory) : EnergyStores where
  thermal := a.heat
  chemical := S3.chemical a
  kinetic := 0
  gravitational := 0
  elastic := 0
  em := 0
  acoustic := 0
  radiative := 0
  metabolic := 0

theorem ofS3Inventory_total (a : S3.Inventory) :
    (ofS3Inventory a).total = S3.energy a := by
  simp only [ofS3Inventory, EnergyStores.total, S3.energy]
  omega

/-! ## 4. Multi-Cell Spatial + Reaction World Ledger & Lift into `History.Segment` -/

structure CellState (nSpecies : Nat) where
  species : Fin nSpecies → Int
  stores : EnergyStores

structure WorldLedger (nCells nElems nSpecies : Nat) where
  cells : Fin nCells → CellState nSpecies
  elemImported : Fin nElems → Int
  elemExported : Fin nElems → Int
  energyImported : Int
  energyExported : Int

structure TransferEdge (nCells : Nat) where
  src : Fin nCells
  dst : Fin nCells
  distinct : src ≠ dst
  q : Int

def transferDelta {nCells : Nat} (es : List (TransferEdge nCells)) (c : Fin nCells) : Int :=
  (es.map (fun e => if e.dst = c then e.q else if e.src = c then -e.q else 0)).sum

def transferOutgoing {nCells : Nat} (es : List (TransferEdge nCells)) (c : Fin nCells) : Int :=
  (es.map (fun e => if e.src = c then e.q else 0)).sum

def transferIncoming {nCells : Nat} (es : List (TransferEdge nCells)) (c : Fin nCells) : Int :=
  (es.map (fun e => if e.dst = c then e.q else 0)).sum

theorem transferDelta_eq_in_sub_out {nCells : Nat} (es : List (TransferEdge nCells)) (c : Fin nCells) :
    transferDelta es c = transferIncoming es c - transferOutgoing es c := by
  induction es with
  | nil => simp [transferDelta, transferIncoming, transferOutgoing]
  | cons e es ih =>
    simp only [transferDelta, transferIncoming, transferOutgoing, List.map_cons, List.sum_cons] at ih ⊢
    by_cases hd : e.dst = c
    · have hs : e.src ≠ c := fun eq => e.distinct (eq.trans hd.symm)
      simp [hd, hs]; omega
    · by_cases hs : e.src = c
      · simp [hd, hs]; omega
      · simp [hd, hs]; omega

theorem sum_transferDelta_zero {nCells : Nat} (es : List (TransferEdge nCells)) :
    ((List.finRange nCells).map (transferDelta es)).sum = 0 := by
  induction es with
  | nil => exact sum_map_eq_zero (List.finRange nCells) (transferDelta []) (fun _ _ => rfl)
  | cons e es ih =>
    have hstep : transferDelta (e :: es) = fun c =>
        (if e.dst = c then e.q else 0) + (if e.src = c then -e.q else 0) + transferDelta es c := by
      funext c
      simp only [transferDelta, List.map_cons, List.sum_cons]
      by_cases hd : e.dst = c
      · have hs : e.src ≠ c := fun eq => e.distinct (eq.trans hd.symm)
        simp [hd, hs]
      · simp [hd]
    rw [hstep, sum_map_add, sum_map_add,
        sum_indicator_nodup (List.finRange nCells) (List.nodup_finRange nCells) e.dst (List.mem_finRange _) e.q,
        sum_indicator_nodup (List.finRange nCells) (List.nodup_finRange nCells) e.src (List.mem_finRange _) (-e.q),
        ih]
    omega

def worldElem {nCells E M R : Nat} (sys : StoichSystem E M R)
    (w : WorldLedger nCells E M) (e : Fin E) : Int :=
  ((List.finRange nCells).map (fun c => sys.elemCount (w.cells c).species e)).sum

def worldEnergy {nCells E M : Nat} (w : WorldLedger nCells E M) : Int :=
  ((List.finRange nCells).map (fun c => (w.cells c).stores.total)).sum

/-- Well-formedness invariant for every cell in the multi-cell ledger:
    nonnegative inventory within capacity and `< 2^31` (no wrap), synchronized
    chemical energy, and nonnegative thermal energy. -/
def WorldWF {nCells E M R : Nat} (sys : StoichSystem E M R)
    (cap : Fin nCells → Fin M → Int) (w : WorldLedger nCells E M) : Prop :=
  ∀ c : Fin nCells,
    (∀ i : Fin M, 0 ≤ (w.cells c).species i ∧ (w.cells c).species i ≤ cap c i ∧ cap c i < 2 ^ 31) ∧
    (w.cells c).stores.chemical = sys.chemEnergy (w.cells c).species ∧
    0 ≤ (w.cells c).stores.thermal

inductive LedgerAction (nCells M R : Nat) where
  | react (c : Fin nCells) (x : Fin R → Nat)
  | conduct (es : List (ConductionStability.Edge nCells))
  | transport (s : Fin M) (es : List (TransferEdge nCells))
  | boundary (c : Fin nCells) (s : Fin M) (dSpecies : Int) (dThermal : Int)

inductive LedgerFail where
  | reservationFailed
  | conductionInvalid
  | receiverOverfull
  | boundaryInvalid
  deriving Repr, DecidableEq

/-- Checked applicability of a `LedgerAction` on state `w`. -/
def ActionAdmissible {nCells E M R : Nat} (sys : StoichSystem E M R)
    (cap : Fin nCells → Fin M → Int) (Kden : Nat)
    (T : Fin nCells → Int → Int)
    (w : WorldLedger nCells E M) : LedgerAction nCells M R → Prop
  | .react c x =>
      sys.RxnReserved (cap c) (w.cells c).species (w.cells c).stores.thermal x
  | .conduct es =>
      FluxValid Kden T (fun c => (w.cells c).stores.thermal) es ∧
      (∀ c : Fin nCells, 0 ≤ (w.cells c).stores.thermal + netDelta es c)
  | .transport s es =>
      (∀ e ∈ es, 0 ≤ e.q) ∧
      (∀ c : Fin nCells, transferOutgoing es c ≤ (w.cells c).species s) ∧
      (∀ c : Fin nCells, (w.cells c).species s + transferIncoming es c ≤ cap c s)
  | .boundary c s dSpecies dThermal =>
      0 ≤ (w.cells c).species s + dSpecies ∧
      (w.cells c).species s + dSpecies ≤ cap c s ∧
      0 ≤ (w.cells c).stores.thermal + dThermal

instance {nCells E M R : Nat} (sys : StoichSystem E M R)
    (cap : Fin nCells → Fin M → Int) (Kden : Nat) (T : Fin nCells → Int → Int)
    (w : WorldLedger nCells E M) (act : LedgerAction nCells M R) :
    Decidable (ActionAdmissible sys cap Kden T w act) := by
  cases act with
  | react c x => unfold ActionAdmissible; infer_instance
  | conduct es => unfold ActionAdmissible FluxValid; infer_instance
  | transport s es => unfold ActionAdmissible; infer_instance
  | boundary c s dS dT => unfold ActionAdmissible; infer_instance

/-- Execute one `LedgerAction` (total mathematical integer update). -/
def applyAction {nCells E M R : Nat} (sys : StoichSystem E M R)
    (w : WorldLedger nCells E M) : LedgerAction nCells M R → WorldLedger nCells E M
  | .react c x =>
      { w with
        cells := fun k =>
          if k = c then
            let st := w.cells c
            let n' := sys.react st.species x
            let stores' := { st.stores with
              chemical := sys.chemEnergy n'
              thermal := st.stores.thermal + sys.totalRxnHeat x }
            ⟨n', stores'⟩
          else w.cells k }
  | .conduct es =>
      { w with
        cells := fun c =>
          let st := w.cells c
          ⟨st.species, { st.stores with thermal := st.stores.thermal + netDelta es c }⟩ }
  | .transport s es =>
      { w with
        cells := fun c =>
          let st := w.cells c
          let d := transferDelta es c
          let n' : Fin M → Int := fun i => if i = s then st.species i + d else st.species i
          ⟨n', { st.stores with chemical := st.stores.chemical + sys.chemE s * d }⟩ }
  | .boundary c s dSpecies dThermal =>
      let dChem := sys.chemE s * dSpecies
      let dE := dChem + dThermal
      { cells := fun k =>
          if k = c then
            let st := w.cells c
            let n' : Fin M → Int := fun i => if i = s then st.species i + dSpecies else st.species i
            ⟨n', { st.stores with
              chemical := st.stores.chemical + dChem
              thermal := st.stores.thermal + dThermal }⟩
          else w.cells k
        elemImported := fun e =>
          let dElem := (sys.C e s : Int) * dSpecies
          w.elemImported e + if 0 ≤ dElem then dElem else 0
        elemExported := fun e =>
          let dElem := (sys.C e s : Int) * dSpecies
          w.elemExported e + if dElem < 0 then -dElem else 0
        energyImported := w.energyImported + if 0 ≤ dE then dE else 0
        energyExported := w.energyExported + if dE < 0 then -dE else 0 }

/-- Single-step preservation theorem for all four S3 pass types:
    preserves `WorldWF`, exact elemental ledger `final + exported - imported`,
    and exact 9-term total energy ledger `final + exported - imported`. -/
theorem applyAction_conserves {nCells E M R : Nat} {sys : StoichSystem E M R}
    (hbal : sys.Balanced) {cap : Fin nCells → Fin M → Int} {Kden : Nat}
    {T : Fin nCells → Int → Int} {w : WorldLedger nCells E M}
    {act : LedgerAction nCells M R}
    (hwf : WorldWF sys cap w) (hadm : ActionAdmissible sys cap Kden T w act) :
    let w' := applyAction sys w act
    WorldWF sys cap w' ∧
    (∀ e : Fin E,
      worldElem sys w' e + w'.elemExported e - w'.elemImported e =
      worldElem sys w e + w.elemExported e - w.elemImported e) ∧
    (worldEnergy w' + w'.energyExported - w'.energyImported =
      worldEnergy w + w.energyExported - w.energyImported) := by
  cases act with
  | react c x =>
    dsimp only [applyAction]
    have hwfC := hwf c
    have hres : sys.RxnReserved (cap c) (w.cells c).species (w.cells c).stores.thermal x := hadm
    refine ⟨?_, ?_, ?_⟩
    · intro k
      by_cases hkc : k = c
      · subst hkc
        simp only [↓reduceIte]
        refine ⟨fun i => ?_, trivial, hres.2.2.2.2.2.2⟩
        have hb := sys.stoich_nonneg_and_bounded hres i
        exact ⟨hb.1, hb.2.1, hres.2.2.2.2.1 i⟩
      · simp only [hkc, ↓reduceIte]
        exact hwf k
    · intro e
      unfold worldElem
      have hcell : ∀ k : Fin nCells,
          sys.elemCount (if k = c then (⟨sys.react (w.cells c).species x,
            { (w.cells c).stores with
              chemical := sys.chemEnergy (sys.react (w.cells c).species x)
              thermal := (w.cells c).stores.thermal + sys.totalRxnHeat x }⟩ : CellState M)
            else w.cells k).species e =
          sys.elemCount (w.cells k).species e := by
        intro k
        by_cases hkc : k = c
        · subst hkc; simp only [↓reduceIte]; exact sys.stoich_element_conserved hbal _ _ e
        · simp only [hkc, ↓reduceIte]
      simp only [hcell]
    · unfold worldEnergy
      have hcell : ∀ k : Fin nCells,
          (if k = c then (⟨sys.react (w.cells c).species x,
            { (w.cells c).stores with
              chemical := sys.chemEnergy (sys.react (w.cells c).species x)
              thermal := (w.cells c).stores.thermal + sys.totalRxnHeat x }⟩ : CellState M)
           else w.cells k).stores.total = (w.cells k).stores.total := by
        intro k
        by_cases hkc : k = c
        · subst hkc
          simp only [↓reduceIte, EnergyStores.total]
          have hlaw := sys.stoich_first_law (w.cells k).species (w.cells k).stores.thermal x
          have hchem := (hwf k).2.1
          omega
        · simp only [hkc, ↓reduceIte]
      simp only [hcell]
  | conduct es =>
    dsimp only [applyAction]
    refine ⟨?_, ?_, ?_⟩
    · intro c
      have hwfC := hwf c
      exact ⟨hwfC.1, hwfC.2.1, hadm.2 c⟩
    · intro e
      rfl
    · unfold worldEnergy
      have htot : ∀ c : Fin nCells,
          ({ (w.cells c).stores with thermal := (w.cells c).stores.thermal + netDelta es c } : EnergyStores).total =
          (w.cells c).stores.total + netDelta es c := by
        intro c; simp only [EnergyStores.total]; omega
      simp only [htot]
      rw [sum_map_add, sum_netDelta_zero]
      omega
  | transport s es =>
    dsimp only [applyAction]
    obtain ⟨hnonneg, hout, hin⟩ := hadm
    have hchemUpdate : ∀ (c : Fin nCells),
        sys.chemEnergy (fun i => if i = s then (w.cells c).species i + transferDelta es c else (w.cells c).species i) =
        sys.chemEnergy (w.cells c).species + sys.chemE s * transferDelta es c := by
      intro c
      unfold StoichSystem.chemEnergy
      have hpt : ∀ i : Fin M,
          sys.chemE i * (if i = s then (w.cells c).species i + transferDelta es c else (w.cells c).species i) =
          if i = s then sys.chemE s * ((w.cells c).species s + transferDelta es c)
          else sys.chemE i * (w.cells c).species i := by
        intro i; by_cases h : i = s <;> simp [h]
      simp only [hpt]
      rw [sum_update_nodup (List.finRange M) (List.nodup_finRange M) s (List.mem_finRange s)]
      rw [Int.mul_add]
      omega
    refine ⟨?_, ?_, ?_⟩
    · intro c
      have hwfC := hwf c
      refine ⟨fun i => ?_, ?_, hwfC.2.2⟩
      · by_cases his : i = s
        · subst his
          simp only [↓reduceIte]
          have hdeq := transferDelta_eq_in_sub_out es c
          have hin0 : 0 ≤ transferIncoming es c := by
            unfold transferIncoming
            apply sum_map_nonneg
            intro e he; split; exact hnonneg e he; omega
          have hout0 : 0 ≤ transferOutgoing es c := by
            unfold transferOutgoing
            apply sum_map_nonneg
            intro e he; split; exact hnonneg e he; omega
          have ho := hout c
          have hi := hin c
          have hw := (hwfC.1 i).2.2
          omega
        · simp only [his, ↓reduceIte]
          exact hwfC.1 i
      · simp only [hchemUpdate c, hwfC.2.1]
    · intro e
      unfold worldElem
      have helemCell : ∀ c : Fin nCells,
          sys.elemCount (fun i => if i = s then (w.cells c).species i + transferDelta es c else (w.cells c).species i) e =
          sys.elemCount (w.cells c).species e + (sys.C e s : Int) * transferDelta es c := by
        intro c
        unfold StoichSystem.elemCount
        have hpt : ∀ i : Fin M,
            (sys.C e i : Int) * (if i = s then (w.cells c).species i + transferDelta es c else (w.cells c).species i) =
            if i = s then (sys.C e s : Int) * ((w.cells c).species s + transferDelta es c)
            else (sys.C e i : Int) * (w.cells c).species i := by
          intro i; by_cases h : i = s <;> simp [h]
        simp only [hpt]
        rw [sum_update_nodup (List.finRange M) (List.nodup_finRange M) s (List.mem_finRange s)]
        rw [Int.mul_add]
        omega
      simp only [helemCell]
      rw [sum_map_add, sum_map_mul_left, sum_transferDelta_zero, Int.mul_zero]
      omega
    · unfold worldEnergy
      have htot : ∀ c : Fin nCells,
          ({ (w.cells c).stores with
              chemical := (w.cells c).stores.chemical + sys.chemE s * transferDelta es c } : EnergyStores).total =
          (w.cells c).stores.total + sys.chemE s * transferDelta es c := by
        intro c; simp only [EnergyStores.total]; omega
      simp only [htot]
      rw [sum_map_add, sum_map_mul_left, sum_transferDelta_zero, Int.mul_zero]
      omega
  | boundary c s dSpecies dThermal =>
    dsimp only [applyAction]
    obtain ⟨hlo, hhi, hth⟩ := hadm
    have hchemUpdate :
        sys.chemEnergy (fun i => if i = s then (w.cells c).species i + dSpecies else (w.cells c).species i) =
        sys.chemEnergy (w.cells c).species + sys.chemE s * dSpecies := by
      unfold StoichSystem.chemEnergy
      have hpt : ∀ i : Fin M,
          sys.chemE i * (if i = s then (w.cells c).species i + dSpecies else (w.cells c).species i) =
          if i = s then sys.chemE s * ((w.cells c).species s + dSpecies)
          else sys.chemE i * (w.cells c).species i := by
        intro i; by_cases h : i = s <;> simp [h]
      simp only [hpt]
      rw [sum_update_nodup (List.finRange M) (List.nodup_finRange M) s (List.mem_finRange s)]
      rw [Int.mul_add]
      omega
    refine ⟨?_, ?_, ?_⟩
    · intro k
      by_cases hkc : k = c
      · subst hkc
        simp only [↓reduceIte]
        have hwfC := hwf k
        refine ⟨fun i => ?_, ?_, hth⟩
        · by_cases his : i = s
          · subst his; simp only [↓reduceIte]; exact ⟨hlo, hhi, (hwfC.1 i).2.2⟩
          · simp only [his, ↓reduceIte]; exact hwfC.1 i
        · rw [hchemUpdate, hwfC.2.1]
      · simp only [hkc, ↓reduceIte]
        exact hwf k
    · intro e
      unfold worldElem
      have helemCell :
          sys.elemCount (fun i => if i = s then (w.cells c).species i + dSpecies else (w.cells c).species i) e =
          sys.elemCount (w.cells c).species e + (sys.C e s : Int) * dSpecies := by
        unfold StoichSystem.elemCount
        have hpt : ∀ i : Fin M,
            (sys.C e i : Int) * (if i = s then (w.cells c).species i + dSpecies else (w.cells c).species i) =
            if i = s then (sys.C e s : Int) * ((w.cells c).species s + dSpecies)
            else (sys.C e i : Int) * (w.cells c).species i := by
          intro i; by_cases h : i = s <;> simp [h]
        simp only [hpt]
        rw [sum_update_nodup (List.finRange M) (List.nodup_finRange M) s (List.mem_finRange s)]
        rw [Int.mul_add]
        omega
      have hmap : ∀ k : Fin nCells,
          sys.elemCount (if k = c then (⟨fun i => if i = s then (w.cells c).species i + dSpecies else (w.cells c).species i,
            { (w.cells c).stores with
              chemical := (w.cells c).stores.chemical + sys.chemE s * dSpecies
              thermal := (w.cells c).stores.thermal + dThermal }⟩ : CellState M) else w.cells k).species e =
          if k = c then sys.elemCount (w.cells c).species e + (sys.C e s : Int) * dSpecies
          else sys.elemCount (w.cells k).species e := by
        intro k
        by_cases hkc : k = c
        · subst hkc; simp only [↓reduceIte]; exact helemCell
        · simp only [hkc, ↓reduceIte]
      simp only [hmap]
      rw [sum_update_nodup (List.finRange nCells) (List.nodup_finRange nCells) c (List.mem_finRange c)]
      split <;> split <;> omega
    · unfold worldEnergy
      have hmap : ∀ k : Fin nCells,
          (if k = c then (⟨fun i => if i = s then (w.cells c).species i + dSpecies else (w.cells c).species i,
            { (w.cells c).stores with
              chemical := (w.cells c).stores.chemical + sys.chemE s * dSpecies
              thermal := (w.cells c).stores.thermal + dThermal }⟩ : CellState M)
           else w.cells k).stores.total =
          if k = c then (w.cells c).stores.total + (sys.chemE s * dSpecies + dThermal)
          else (w.cells k).stores.total := by
        intro k
        by_cases hkc : k = c
        · subst hkc; simp only [↓reduceIte, EnergyStores.total]; omega
        · simp only [hkc, ↓reduceIte]
      simp only [hmap]
      rw [sum_update_nodup (List.finRange nCells) (List.nodup_finRange nCells) c (List.mem_finRange c)]
      split <;> split <;> omega

/-- Lift the multi-cell spatial + reaction + conduction + boundary transitions
    directly into `History.Segment`: every admitted history preserves `WorldWF`,
    all elemental signed ledgers, and the 9-term total energy ledger across
    arbitrary mixed sequences and cuts. -/
theorem spatial_reaction_segment_lift
    {nC nE nM nR : Nat} {DD FF RR : Type}
    {sys : StoichSystem nE nM nR} (hbal : sys.Balanced)
    {cap : Fin nC → Fin nM → Int} {Kden : Nat} {T : Fin nC → Int → Int}
    (pol : Policy (WorldLedger nC nE nM) DD FF RR)
    (hguard : ∀ (w : WorldLedger nC nE nM) (act : LedgerAction nC nM nR),
      WorldWF sys cap w →
      pol.check w (applyAction sys w act) = none →
      ActionAdmissible sys cap Kden T w act)
    (s t : History.Cursor (WorldLedger nC nE nM) DD FF RR)
    (xs : List (LedgerAction nC nM nR))
    (hwf0 : WorldWF sys cap s.state.world)
    (hseg : Segment pol (applyAction sys) s xs t) :
    WorldWF sys cap t.state.world ∧
    (∀ e : Fin nE,
      worldElem sys t.state.world e + t.state.world.elemExported e - t.state.world.elemImported e =
      worldElem sys s.state.world e + s.state.world.elemExported e - s.state.world.elemImported e) ∧
    (worldEnergy t.state.world + t.state.world.energyExported - t.state.world.energyImported =
      worldEnergy s.state.world + s.state.world.energyExported - s.state.world.energyImported) := by
  let inv : WorldLedger nC nE nM → Prop := fun w =>
    WorldWF sys cap w ∧
    (∀ e : Fin nE,
      worldElem sys w e + w.elemExported e - w.elemImported e =
      worldElem sys s.state.world e + s.state.world.elemExported e - s.state.world.elemImported e) ∧
    (worldEnergy w + w.energyExported - w.energyImported =
      worldEnergy s.state.world + s.state.world.energyExported - s.state.world.energyImported)
  have hstart : inv s.state.world := ⟨hwf0, fun _ => rfl, rfl⟩
  have hpres := History.preserve pol (applyAction sys) inv (fun w act hi hok => by
    have hadm := hguard w act hi.1 hok
    have hstep := applyAction_conserves hbal hi.1 hadm
    exact ⟨hstep.1, fun e => (hstep.2.1 e).trans (hi.2.1 e), hstep.2.2.trans hi.2.2⟩) s hstart xs
  rw [hseg.1] at hpres
  exact hpres

/-- Direct refinement from the existing `WrelaVerify.S3.Sequence` (from
    `ConservationLedger.lean`) into `History.Segment` with 9-term `EnergyStores`
    accounting `final + exported = initial + imported`. -/
structure S3LedgerWord where
  inv : S3.Inventory
  imported : Int
  exported : Int
  deriving Repr, DecidableEq

def s3WordStep (w : S3LedgerWord) (inp : S3.Extents × Int) : S3LedgerWord :=
  let (x, q) := inp
  ⟨S3.evolve w.inv x q,
   w.imported + if 0 ≤ q then q else 0,
   w.exported + if q < 0 then -q else 0⟩

def s3WordPolicy : Policy S3LedgerWord Nat Unit Unit where
  check before after :=
    -- Verify nonnegativity, capacity, and conservation on the candidate
    if decide (S3.fits before.inv ∧ S3.fits after.inv ∧
               S3.count after.inv = S3.count before.inv ∧
               (ofS3Inventory after.inv).total + after.exported - after.imported =
               (ofS3Inventory before.inv).total + before.exported - before.imported) then
      none
    else some ()
  observe n _ _ := (n + 1, [])

theorem s3_sequence_refines_segment {a b : S3.Inventory} {q : Int}
    (hseq : S3.Sequence a b q) :
    ∃ (xs : List (S3.Extents × Int)) (t : History.Cursor S3LedgerWord Nat Unit Unit),
      Segment s3WordPolicy s3WordStep ⟨⟨⟨a, 0, 0⟩, 0, []⟩, [], []⟩ xs t ∧
      t.state.world.inv = b ∧
      S3.count t.state.world.inv = S3.count a ∧
      (ofS3Inventory t.state.world.inv).total + t.state.world.exported =
        (ofS3Inventory a).total + t.state.world.imported ∧
      t.state.world.imported - t.state.world.exported = q := by
  induction hseq with
  | nil =>
    refine ⟨[], ⟨⟨⟨a, 0, 0⟩, 0, []⟩, [], []⟩, History.identity _ _ _, rfl, rfl,
      by simp, by simp⟩
  | @more b c x net dq earlier next ih =>
    obtain ⟨xs, mid, hseg, hinv, hcnt, hbal, hnet⟩ := ih
    have hsafe := S3.commit_safe next
    have hperm : S3.permitted b x dq := by
      unfold S3.commit at next
      split at next <;> simp_all
    have hcEq : c = S3.evolve b x dq := by
      unfold S3.commit at next
      simp [hperm] at next
      exact next.symm
    have hready : mid.reasons = [] := by
      -- Every step in `s3WordPolicy` has `observe` returning `[]` and valid checks.
      -- Direct from `hseg`: if `mid.reasons ≠ []` we'd still be okay? Actually prove by induction!
      have hno : ∀ (s0 : History.Cursor S3LedgerWord Nat Unit Unit) (ys : List (S3.Extents × Int)),
          s0.reasons = [] →
          (History.advance s3WordPolicy s3WordStep s0 ys).state.committedRev.length =
            s0.state.committedRev.length + ys.length →
          (History.advance s3WordPolicy s3WordStep s0 ys).reasons = [] := by
        intro s0 ys
        induction ys generalizing s0 with
        | nil => intro h _; exact h
        | cons y ys ih2 =>
          intro h0 hlen
          simp only [History.advance, h0, List.isEmpty_nil, ↓reduceIte, FirstStop.push,
            History.accept] at hlen ⊢
          cases hchk : s3WordPolicy.check s0.state.world (s3WordStep s0.state.world y) with
          | some f =>
            simp only [hchk] at hlen
            rw [History.sealed _ _ _ (by simp)] at hlen
            simp at hlen
          | none =>
            have hobs : s3WordPolicy.observe s0.state.detector s0.state.world (s3WordStep s0.state.world y) =
                (s0.state.detector + 1, []) := rfl
            simp only [hchk, hobs, List.map_nil] at hlen ⊢
            apply ih2 _ rfl
            simp only [List.length_cons] at hlen ⊢
            omega
      rw [← hseg.1]
      exact hno _ xs rfl (by rw [hseg.1]; exact hseg.2)
    have hchk : s3WordPolicy.check mid.state.world (s3WordStep mid.state.world (x, dq)) = none := by
      simp only [s3WordPolicy, s3WordStep, hinv, ← hcEq, ofS3Inventory_total]
      have h1 : S3.fits b := hperm.1
      have h2 : S3.fits c := hsafe.1
      have h3 : S3.count c = S3.count b := hsafe.2.1
      have h4 : S3.energy c = S3.energy b + dq := hsafe.2.2.1
      have h5 : S3.energy c + (mid.state.world.exported + if dq < 0 then -dq else 0) -
          (mid.state.world.imported + if 0 ≤ dq then dq else 0) =
          S3.energy b + mid.state.world.exported - mid.state.world.imported := by
        split <;> split <;> omega
      simp [h1, h2, h3, h5]
    have hsingle := History.single s3WordPolicy s3WordStep mid (x, dq) hready hchk
    have hpush : (FirstStop.push (History.accept s3WordPolicy) mid
        (s3WordStep mid.state.world (x, dq))).state.world = s3WordStep mid.state.world (x, dq) := by
      simp only [FirstStop.push, History.accept, hchk]
    refine ⟨xs ++ [(x, dq)], FirstStop.push (History.accept s3WordPolicy) mid
      (s3WordStep mid.state.world (x, dq)), History.compose _ _ hseg hsingle, ?_, ?_, ?_, ?_⟩
    · rw [hpush]; simp [s3WordStep, hinv, hcEq]
    · rw [hpush]; simp [s3WordStep, hinv, ← hcEq, hsafe.2.1]; exact hinv ▸ hcnt
    · rw [hpush]
      simp only [s3WordStep, hinv, ← hcEq, ofS3Inventory_total] at hbal ⊢
      have h4 := hsafe.2.2.1
      split <;> split <;> omega
    · rw [hpush]
      simp only [s3WordStep]
      split <;> split <;> omega

/-! ## 5. Concrete Counterexample Proofs & Inhabited Multi-Cell Witness -/

/-- Counterexample 1 (32-bit wrap rejected): two positive u32 values `2^31 + 10`
    wrap modulo `2^32` to `20`, whereas exact integer addition yields `2^32 + 20 ≠ 20`.
    Width checking `cap < 2^31` rejects the overflowing store before narrowing. -/
theorem wrap_counterexample :
    let a : BitVec 32 := BitVec.ofNat 32 (2 ^ 31 + 10)
    (a + a).toNat = 20 ∧
    a.toNat + a.toNat = 2 ^ 32 + 20 ∧
    (a + a).toNat ≠ a.toNat + a.toNat ∧
    ¬ ((2 ^ 31 + 10 : Int) < 2 ^ 31) := by
  decide

/-- Counterexample 2 (unfunded endothermic heat): iron reduction (`reduce = 1`)
    requires `47820` thermal units; attempting it with `heat = 1000` is rejected by
    both `S3.commit` and `StoichSystem.RxnReserved`. -/
theorem unfunded_heat_counterexample :
    let inv : S3.Inventory := ⟨0, 3, 0, 0, 0, 2, 0, 0, 1000⟩
    let x   : S3.Extents := ⟨0, 0, 0, 1, 0⟩
    let n   : Fin 7 → Int := fun i => match i.val with | 1 => 3 | 5 => 2 | _ => 0
    let cap : Fin 7 → Int := fun _ => 32
    let xr  : Fin 4 → Nat := fun r => if r.val = 2 then 1 else 0
    S3.commit inv x 0 = none ∧
    ¬ s3Fixture.RxnReserved cap n 1000 xr := by
  decide

/-- Counterexample 3 (reverse-reaction pair from empty store): net stoichiometry
    `S * x = 0` would satisfy net nonnegativity `n + S * x = 0 >= 0` on an empty
    store, YET gross reactant reservation `A * x <= n` rejects it! -/
def reversePairSys : StoichSystem 1 2 2 where
  C := fun _ _ => 1
  A := fun i r => if i.val = r.val then 1 else 0
  B := fun i r => if i.val = r.val then 0 else 1
  Cat := fun _ _ => 0
  chemE := fun _ => 10
  massW := fun _ => 1

theorem empty_reverse_pair_counterexample :
    let n   : Fin 2 → Int := fun _ => 0
    let cap : Fin 2 → Int := fun _ => 10
    let x   : Fin 2 → Nat := fun _ => 1
    reversePairSys.Balanced ∧
    (∀ i : Fin 2, reversePairSys.react n x i = 0) ∧
    ¬ reversePairSys.RxnReserved cap n 0 x := by
  decide

/-- Counterexample 4 (missing catalyst): firing a reaction with `Cat 0 0 = 1`
    when species `0` has zero inventory is rejected by `RxnReserved`. -/
def catalyzedSys : StoichSystem 1 2 1 where
  C := fun _ _ => 1
  A := fun i _ => if i.val = 1 then 1 else 0
  B := fun i _ => if i.val = 1 then 1 else 0
  Cat := fun i _ => if i.val = 0 then 1 else 0
  chemE := fun _ => 10
  massW := fun _ => 1

theorem missing_catalyst_counterexample :
    let n   : Fin 2 → Int := fun i => if i.val = 1 then 5 else 0
    let cap : Fin 2 → Int := fun _ => 10
    let x   : Fin 1 → Nat := fun _ => 1
    catalyzedSys.Balanced ∧
    ¬ catalyzedSys.RxnReserved cap n 0 x := by
  decide

/-- Counterexample 5 (overfull receiver): offering `5` units to a receiver cell
    with `n = 7, cap = 10` exceeds free capacity `3` and is rejected by
    `ActionAdmissible`, while offering `3` units is admitted. -/
theorem overfull_receiver_counterexample :
    let cap : Fin 2 → Fin 7 → Int := fun _ _ => 10
    let cell0 : CellState 7 :=
      ⟨fun i => if i.val = 4 then 8 else 0, ⟨10, 0, 0, 0, 0, 0, 0, 0, 0⟩⟩
    let cell1 : CellState 7 :=
      ⟨fun i => if i.val = 4 then 7 else 0, ⟨10, 0, 0, 0, 0, 0, 0, 0, 0⟩⟩
    let w : WorldLedger 2 4 7 := ⟨fun c => if c.val = 0 then cell0 else cell1, fun _ => 0, fun _ => 0, 0, 0⟩
    let badEdge  : TransferEdge 2 := ⟨⟨0, by decide⟩, ⟨1, by decide⟩, by decide, 5⟩
    let goodEdge : TransferEdge 2 := ⟨⟨0, by decide⟩, ⟨1, by decide⟩, by decide, 3⟩
    let T : Fin 2 → Int → Int := fun _ h => h
    ¬ ActionAdmissible s3Fixture cap 2 T w (.transport ⟨4, by decide⟩ [badEdge]) ∧
      ActionAdmissible s3Fixture cap 2 T w (.transport ⟨4, by decide⟩ [goodEdge]) := by
  decide

/-- Concrete inhabited multi-cell witness: 2-cell world executing (1) exothermic
    wood burning in cell 0, (2) simultaneous heat conduction cell 0 -> cell 1
    with strict Lyapunov descent `Delta V < 0`, and (3) water transport cell 0 -> cell 1
    under capacity checks, conserving all 4 elements and all 9 energy terms. -/
theorem multicell_ledger_segment_witness :
    let cap : Fin 2 → Fin 7 → Int := fun _ _ => 32
    let n0 : Fin 7 → Int := fun i => match i.val with | 0 => 2 | 2 => 2 | _ => 0
    let n1 : Fin 7 → Int := fun _ => 0
    let w0 : WorldLedger 2 4 7 :=
      ⟨fun c => if c.val = 0 then ⟨n0, ⟨10, 160, 0, 0, 0, 0, 0, 0, 0⟩⟩
                             else ⟨n1, ⟨10, 0, 0, 0, 0, 0, 0, 0, 0⟩⟩,
       fun _ => 0, fun _ => 0, 0, 0⟩
    let T : Fin 2 → Int → Int := fun _ h => h
    let act1 : LedgerAction 2 7 4 := .react ⟨0, by decide⟩ (fun r => if r.val = 0 then 1 else 0)
    let w1 := applyAction s3Fixture w0 act1
    let cEdge : ConductionStability.Edge 2 := ⟨⟨0, by decide⟩, ⟨1, by decide⟩, by decide, 1, by decide, 20⟩
    let act2 : LedgerAction 2 7 4 := .conduct [cEdge]
    let w2 := applyAction s3Fixture w1 act2
    let tEdge : TransferEdge 2 := ⟨⟨0, by decide⟩, ⟨1, by decide⟩, by decide, 1⟩
    let act3 : LedgerAction 2 7 4 := .transport ⟨4, by decide⟩ [tEdge]
    let w3 := applyAction s3Fixture w2 act3
    ActionAdmissible s3Fixture cap 4 T w0 act1 ∧
    ActionAdmissible s3Fixture cap 4 T w1 act2 ∧
    ActionAdmissible s3Fixture cap 4 T w2 act3 ∧
    deltaV T (fun c => (w1.cells c).stores.thermal) [cEdge] < 0 ∧
    (∀ e : Fin 4, worldElem s3Fixture w3 e = worldElem s3Fixture w0 e) ∧
    worldEnergy w3 = worldEnergy w0 ∧
    (w3.cells ⟨0, by decide⟩).stores.thermal = 70 ∧
    (w3.cells ⟨1, by decide⟩).stores.thermal = 30 ∧
    (w3.cells ⟨1, by decide⟩).species ⟨4, by decide⟩ = 1 := by
  decide

end WrelaVerify.LedgerLift
