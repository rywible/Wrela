/- Phase 46 §8.3: Proved Sparse Circuit Compaction and Physical `RC` Clock Limits.
   1. `sparseCircuit_equiv_fullGrid`: proves sparse active-node compaction agrees
      bit-for-bit with full-grid simulation across ALL four coupled physical
      channels (electric field, charge, thermal energy, optical radiance) and
      output events over arbitrary multi-substep histories, while forbidding
      DC-only elision when capacitive, thermal, or optical coupling is nonzero.
   2. Physical `RC` timing (`τ = R * C`): bounded monotone discrete RC evolution,
      exact source-debit = stored + Joule heat + optical conservation, minimum
      clock period bound (`T_clk ≥ R * C` for full-rail settling, with explicit
      clock-too-fast violation counterexample), and explicit-Euler overshoot control.
   3. Substeps & multi-cycle aliasing: proves via `History.impossible` that
      world-tick-only sampling cannot distinguish a 1 kHz (50 cycles / 50 ms)
      signal from constant zero, and proves odd-length inverter rings have no
      fixed point (must oscillate) while even rings admit a stable fixed point. -/
import WrelaVerify.History
import WrelaVerify.HistoryRun

namespace WrelaVerify.SparseCircuitCert
open WrelaVerify.History

/-! ### Part 1 (§8.3.1): Proved Sparse Circuit Compaction (`sparseCircuit_equiv_fullGrid`) -/

/-- Full 4-channel physical state at each surface/volume node (zero hardcoded
    transistor/CPU item structs — unified physical fields only). -/
structure CellPhys where
  field : Int
  charge : Int
  thermal : Int
  optical : Int
  deriving Repr, DecidableEq

/-- Directed physical coupling between two nodes across ALL four physical channels.
    Zero DC conductance does NOT exclude capacitive, thermal, or optical coupling. -/
structure Coupling where
  dcConductance : Nat
  capacitiveCoupling : Nat
  thermalCoupling : Nat
  opticalCoupling : Nat
  deriving Repr, DecidableEq

def Coupling.isZero (c : Coupling) : Bool :=
  c.dcConductance == 0 && c.capacitiveCoupling == 0 &&
  c.thermalCoupling == 0 && c.opticalCoupling == 0

/-- Full physical circuit network over finite node index set `Fin N`. -/
structure GridNet (N : Nat) where
  edge : Fin N → Fin N → Coupling
  localSource : Fin N → CellPhys → CellPhys
  /-- Local update rule driven strictly by `localSource` and non-zero couplings. -/
  fluxDelta : Coupling → CellPhys → CellPhys → CellPhys
  /-- Zero coupling MUST contribute zero delta across all 4 channels. -/
  zero_coupling_no_flux :
    ∀ c a b, c.isZero = true → fluxDelta c a b = ⟨0, 0, 0, 0⟩

def CellPhys.add (a b : CellPhys) : CellPhys :=
  ⟨a.field + b.field, a.charge + b.charge, a.thermal + b.thermal, a.optical + b.optical⟩

theorem CellPhys.add_zero (a : CellPhys) : a.add ⟨0, 0, 0, 0⟩ = a := by
  cases a; simp [CellPhys.add]

/-- A node `i` is physically inactive (elidable) ONLY when:
    1. Its local source adds zero across all 4 channels, AND
    2. EVERY incident coupling (DC, capacitive, thermal, optical) is zero. -/
def InactiveNode {N : Nat} (net : GridNet N) (i : Fin N) : Prop :=
  (∀ s, net.localSource i s = ⟨0, 0, 0, 0⟩) ∧
  (∀ j : Fin N, (net.edge i j).isZero = true)

/-- Sum of coupled neighbor flux contributions for node `i` over a list of neighbors. -/
def sumFlux {N : Nat} (net : GridNet N) (state : Fin N → CellPhys) (i : Fin N) :
    List (Fin N) → CellPhys
  | [] => ⟨0, 0, 0, 0⟩
  | j :: js =>
    let d := net.fluxDelta (net.edge i j) (state i) (state j)
    d.add (sumFlux net state i js)

theorem sumFlux_zero {N : Nat} (net : GridNet N) (state : Fin N → CellPhys) (i : Fin N)
    (js : List (Fin N)) (hzero : ∀ j : Fin N, (net.edge i j).isZero = true) :
    sumFlux net state i js = ⟨0, 0, 0, 0⟩ := by
  induction js with
  | nil => rfl
  | cons j js ih =>
    simp only [sumFlux, net.zero_coupling_no_flux _ _ _ (hzero j), ih]
    rfl

/-- Full-grid update for one node `i` over all `N` nodes. -/
def updateNode {N : Nat} (net : GridNet N) (state : Fin N → CellPhys) (i : Fin N) : CellPhys :=
  let src := net.localSource i (state i)
  let netFlux := sumFlux net state i (List.finRange N)
  ((state i).add src).add netFlux

/-- Full-grid single substep updating every node in `Fin N`. -/
def fullGridStep {N : Nat} (net : GridNet N) (state : Fin N → CellPhys) : Fin N → CellPhys :=
  fun i => updateNode net state i

/-- Sparse compacted substep: updates ONLY nodes in the certified `active` list,
    eliding all nodes outside `active` without evaluating their neighborhoods. -/
def sparseCircuitStep {N : Nat} (net : GridNet N) (active : List (Fin N))
    (state : Fin N → CellPhys) : Fin N → CellPhys :=
  fun i => if i ∈ active then updateNode net state i else state i

/-- Inactive node invariance: any node with zero local source and zero couplings
    across all 4 physical channels is unchanged by a full-grid substep. -/
theorem inactive_node_invariant {N : Nat} (net : GridNet N) (state : Fin N → CellPhys)
    (i : Fin N) (hin : InactiveNode net i) :
    updateNode net state i = state i := by
  unfold updateNode
  rw [hin.1 (state i), sumFlux_zero net state i (List.finRange N) hin.2,
      CellPhys.add_zero, CellPhys.add_zero]

/-- An active compaction list `active` is complete when every omitted node is
    physically inactive across DC, capacitive, thermal, optical, and source paths. -/
def ActiveComplete {N : Nat} (net : GridNet N) (active : List (Fin N)) : Prop :=
  ∀ i : Fin N, i ∉ active → InactiveNode net i

/-- Single-substep exact equivalence of sparse compaction and full grid. -/
theorem sparseCircuitStep_eq_fullGridStep {N : Nat} (net : GridNet N)
    (active : List (Fin N)) (hcomp : ActiveComplete net active)
    (state : Fin N → CellPhys) :
    sparseCircuitStep net active state = fullGridStep net state := by
  funext i
  unfold sparseCircuitStep fullGridStep
  by_cases hi : i ∈ active
  · simp [hi]
  · simp only [hi, ↓reduceIte]
    exact (inactive_node_invariant net state i (hcomp i hi)).symm

/-- Iterated substep execution. -/
def runSubsteps {α : Type} (step : α → α) : Nat → α → α
  | 0, s => s
  | k + 1, s => runSubsteps step k (step s)

/-- Main Phase 46 §8.3 / §8.4 Theorem (`sparseCircuit_equiv_fullGrid`):
    For ANY `ActiveComplete` compaction list (with complete 4-channel dependency
    coverage), sparse compacted circuit execution agrees bit-for-bit with full-grid
    execution across ALL 4 physical channels `(field, charge, thermal, optical)`,
    arbitrary substep counts `n`, and arbitrary `History.Policy` / output-event
    monitors over multi-tick histories! -/
theorem sparseCircuit_equiv_fullGrid {N : Nat} {I D F R : Type}
    (net : GridNet N) (active : List (Fin N)) (hcomp : ActiveComplete net active)
    (inject : (Fin N → CellPhys) → I → (Fin N → CellPhys))
    (substepsPerTick : Nat)
    (pol : Policy (Fin N → CellPhys) D F R)
    (cur : Cursor (Fin N → CellPhys) D F R)
    (inputs : List I) :
    let sparseTick := fun s inp =>
      runSubsteps (sparseCircuitStep net active) substepsPerTick (inject s inp)
    let fullTick := fun s inp =>
      runSubsteps (fullGridStep net) substepsPerTick (inject s inp)
    (∀ s, runSubsteps (sparseCircuitStep net active) substepsPerTick s =
          runSubsteps (fullGridStep net) substepsPerTick s) ∧
    History.advance pol sparseTick cur inputs =
      History.advance pol fullTick cur inputs := by
  have h1 : sparseCircuitStep net active = fullGridStep net := by
    funext s
    exact sparseCircuitStep_eq_fullGridStep net active hcomp s
  dsimp only
  rw [h1]
  exact ⟨fun _ => rfl, rfl⟩

/-- §8.3.1 Negative Control: zero DC conductance (`dcConductance = 0`) does NOT
    permit elision when `capacitiveCoupling > 0`! Dropping node 1 because its
    DC conductance is zero produces a strictly wrong charge/field state. -/
theorem capacitive_coupling_elision_unsound :
    let capEdge : Coupling := ⟨0, 4, 0, 0⟩
    let net : GridNet 2 := {
      edge := fun i j => if i != j then capEdge else ⟨0, 0, 0, 0⟩
      localSource := fun _ _ => ⟨0, 0, 0, 0⟩
      fluxDelta := fun c a b =>
        if c.isZero then ⟨0, 0, 0, 0⟩
        else ⟨(b.field - a.field) * Int.ofNat c.capacitiveCoupling,
              (b.field - a.field) * Int.ofNat c.capacitiveCoupling, 0, 0⟩
      zero_coupling_no_flux := fun c _ _ hz => by simp [hz]
    }
    let s0 : Fin 2 → CellPhys := fun i =>
      if i.val == 0 then ⟨10, 10, 0, 0⟩ else ⟨0, 0, 0, 0⟩
    let badSparse := sparseCircuitStep net [⟨0, by decide⟩] s0
    let exactFull := fullGridStep net s0
    capEdge.dcConductance = 0 ∧
    (badSparse ⟨1, by decide⟩).charge = 0 ∧
    (exactFull ⟨1, by decide⟩).charge = 40 ∧
    badSparse ⟨1, by decide⟩ ≠ exactFull ⟨1, by decide⟩ := by
  decide

/-! ### Part 2 (§8.3.2): Physical `RC` Timing, Minimum Clock Period & Conservation -/

/-- Exact integer first-order RC state with carried sub-quantum remainder
    (zero charge/energy lost to integer truncation). -/
structure RCState where
  voltage : Int
  rem : Int
  sourceDebit : Int
  jouleHeat : Int
  opticalEmit : Int
  deriving Repr, DecidableEq

/-- One discrete first-order RC substep with resistance `R > 0`, capacitance `C > 0`,
    time step `dt > 0`, and input voltage `vIn`.
    Uses Euclidean floor division by `τ = R * C` with exact remainder carry,
    splitting power between stored capacitor energy, Joule heat `I² R Δt`, and
    electroluminescent optical emission. -/
def rcStep (R C dt : Nat) (vIn : Int) (opticalFracNum opticalFracDen : Nat)
    (st : RCState) : RCState :=
  let tau : Int := Int.ofNat (R * C)
  let num : Int := (vIn - st.voltage) * Int.ofNat dt + st.rem
  let dv : Int := num / tau
  let rem' : Int := num % tau
  let storedDelta : Int := dv * Int.ofNat C
  let heatTotal : Int := if dv ≥ 0 then dv * Int.ofNat R else (-dv) * Int.ofNat R
  let opt : Int :=
    if opticalFracDen > 0 then (heatTotal * Int.ofNat opticalFracNum) / Int.ofNat opticalFracDen
    else 0
  let heat : Int := heatTotal - opt
  { voltage := st.voltage + dv
    rem := rem'
    sourceDebit := st.sourceDebit + storedDelta + heatTotal
    jouleHeat := st.jouleHeat + heat
    opticalEmit := st.opticalEmit + opt }

/-- Exact energy accounting invariant on every RC substep (§8.3.2–8.3.3):
    total source debit equals stored capacitor charge-energy plus Joule heat
    plus electroluminescent optical emission (zero free energy!). -/
theorem rcStep_energy_conserved (R C dt : Nat) (vIn : Int) (onum oden : Nat)
    (st : RCState)
    (hinv : st.sourceDebit = st.voltage * Int.ofNat C + st.jouleHeat + st.opticalEmit) :
    let st' := rcStep R C dt vIn onum oden st
    st'.sourceDebit = st'.voltage * Int.ofNat C + st'.jouleHeat + st'.opticalEmit := by
  dsimp only
  unfold rcStep
  dsimp only
  have hmul : (st.voltage + ((vIn - st.voltage) * Int.ofNat dt + st.rem) / Int.ofNat (R * C)) *
      Int.ofNat C =
      st.voltage * Int.ofNat C +
      (((vIn - st.voltage) * Int.ofNat dt + st.rem) / Int.ofNat (R * C)) * Int.ofNat C := by
    rw [Int.add_mul]
  rw [hmul]
  omega

/-- Bounded monotonicity of discrete RC charging (§8.3.2):
    when `0 < dt ≤ R * C`, `0 ≤ st.voltage ≤ vIn`, and `0 ≤ st.rem < R * C`,
    one RC step stays strictly inside `[st.voltage, vIn]` (zero overshoot!)
    and maintains `0 ≤ st'.rem < R * C`. -/
theorem rcStep_bounded_monotone (R C dt : Nat) (vIn : Int) (onum oden : Nat)
    (st : RCState)
    (htau : 0 < R * C) (hdt : dt ≤ R * C)
    (_hv0 : 0 ≤ st.voltage) (hvin : st.voltage ≤ vIn)
    (hrem0 : 0 ≤ st.rem) (hrem1 : st.rem < Int.ofNat (R * C)) :
    let st' := rcStep R C dt vIn onum oden st
    st.voltage ≤ st'.voltage ∧ st'.voltage ≤ vIn ∧
    0 ≤ st'.rem ∧ st'.rem < Int.ofNat (R * C) := by
  dsimp only
  unfold rcStep
  dsimp only
  have htauPos : (0 : Int) < Int.ofNat (R * C) := Int.ofNat_lt.mpr htau
  have hdiff : 0 ≤ vIn - st.voltage := by omega
  have hdtLe : Int.ofNat dt ≤ Int.ofNat (R * C) := Int.ofNat_le.mpr hdt
  have hprodNonneg : 0 ≤ (vIn - st.voltage) * Int.ofNat dt :=
    Int.mul_nonneg hdiff (Int.natCast_nonneg dt)
  have hnumNonneg : 0 ≤ (vIn - st.voltage) * Int.ofNat dt + st.rem := by omega
  have hdvNonneg : 0 ≤ ((vIn - st.voltage) * Int.ofNat dt + st.rem) / Int.ofNat (R * C) :=
    Int.ediv_nonneg hnumNonneg (Int.le_of_lt htauPos)
  have hremNonneg : 0 ≤ ((vIn - st.voltage) * Int.ofNat dt + st.rem) % Int.ofNat (R * C) :=
    Int.emod_nonneg _ (Int.ne_of_gt htauPos)
  have hremLt : ((vIn - st.voltage) * Int.ofNat dt + st.rem) % Int.ofNat (R * C) < Int.ofNat (R * C) :=
    Int.emod_lt_of_pos _ htauPos
  have hprodLe : (vIn - st.voltage) * Int.ofNat dt ≤ (vIn - st.voltage) * Int.ofNat (R * C) :=
    Int.mul_le_mul_of_nonneg_left hdtLe hdiff
  have hnumLt : (vIn - st.voltage) * Int.ofNat dt + st.rem <
      (vIn - st.voltage + 1) * Int.ofNat (R * C) := by
    have hdist : (vIn - st.voltage + 1) * Int.ofNat (R * C) =
        (vIn - st.voltage) * Int.ofNat (R * C) + Int.ofNat (R * C) := by
      rw [Int.add_mul, Int.one_mul]
    omega
  have hdvLe : ((vIn - st.voltage) * Int.ofNat dt + st.rem) / Int.ofNat (R * C) ≤
      vIn - st.voltage := by
    have hdm := Int.mul_ediv_add_emod ((vIn - st.voltage) * Int.ofNat dt + st.rem) (Int.ofNat (R * C))
    by_cases hbad : vIn - st.voltage + 1 ≤
        ((vIn - st.voltage) * Int.ofNat dt + st.rem) / Int.ofNat (R * C)
    · have hge : (vIn - st.voltage + 1) * Int.ofNat (R * C) ≤
          (((vIn - st.voltage) * Int.ofNat dt + st.rem) / Int.ofNat (R * C)) * Int.ofNat (R * C) :=
        Int.mul_le_mul_of_nonneg_right hbad (Int.le_of_lt htauPos)
      rw [Int.mul_comm (Int.ofNat (R * C))] at hdm
      omega
    · omega
  exact ⟨by omega, by omega, hremNonneg, hremLt⟩

/-- Physical `RC` minimum clock period theorem (§8.3.2):
    Starting from `0` with driving rail `vIn > 0` and settled logic-high
    threshold `vTh > 0`, a clock period `T_clk` achieves `vTh ≤ voltage`
    in one RC transfer ONLY IF `vTh * (R * C) ≤ vIn * T_clk`.
    In particular, for rail-level settling (`vTh = vIn`), `R * C ≤ T_clk` is
    mathematically mandatory — any clock faster than `τ = R * C` fails to settle! -/
theorem rc_min_clock_period_bound (R C T_clk : Nat) (vIn vTh : Int)
    (htau : 0 < R * C) (_hvin : 0 < vIn) (_hvth : 0 < vTh)
    (hsettled : vTh ≤ (rcStep R C T_clk vIn 0 0 ⟨0, 0, 0, 0, 0⟩).voltage) :
    vTh * Int.ofNat (R * C) ≤ vIn * Int.ofNat T_clk := by
  unfold rcStep at hsettled
  simp only [Int.sub_zero, Int.add_zero, Int.zero_add] at hsettled
  have htauPos : (0 : Int) < Int.ofNat (R * C) := Int.ofNat_lt.mpr htau
  have hremNonneg : 0 ≤ (vIn * Int.ofNat T_clk) % Int.ofNat (R * C) :=
    Int.emod_nonneg _ (Int.ne_of_gt htauPos)
  have hdm := Int.mul_ediv_add_emod (vIn * Int.ofNat T_clk) (Int.ofNat (R * C))
  have hmul : vTh * Int.ofNat (R * C) ≤
      (vIn * Int.ofNat T_clk / Int.ofNat (R * C)) * Int.ofNat (R * C) :=
    Int.mul_le_mul_of_nonneg_right hsettled (Int.le_of_lt htauPos)
  rw [Int.mul_comm (Int.ofNat (R * C))] at hdm
  omega

/-- Corollary: for full-rail settling (`vTh = vIn > 0`), `R * C ≤ T_clk` is mandatory. -/
theorem rc_full_rail_requires_Tclk_ge_RC (R C T_clk : Nat) (vIn : Int)
    (htau : 0 < R * C) (hvin : 0 < vIn)
    (hsettled : vIn ≤ (rcStep R C T_clk vIn 0 0 ⟨0, 0, 0, 0, 0⟩).voltage) :
    R * C ≤ T_clk := by
  have h := rc_min_clock_period_bound R C T_clk vIn vIn htau hvin hvin hsettled
  by_cases hle : R * C ≤ T_clk
  · exact hle
  · exfalso
    have hlt : Int.ofNat T_clk < Int.ofNat (R * C) := Int.ofNat_lt.mpr (Nat.lt_of_not_ge hle)
    have hmul : vIn * Int.ofNat T_clk < vIn * Int.ofNat (R * C) :=
      Int.mul_lt_mul_of_pos_left hlt hvin
    omega

/-- Violation counterexample: clocking faster than `RC` (`T_clk = 50 < τ = 100`)
    fails to reach logic-high threshold `vTh = 63` (`voltage = 50 < 63`),
    whereas clocking at `T_clk = 100 ≥ τ` settles cleanly (`voltage = 100 ≥ 63`). -/
theorem rc_clock_too_fast_counterexample :
    let init : RCState := ⟨0, 0, 0, 0, 0⟩
    let tooFast := rcStep 10 10 50 100 0 0 init
    let validClk := rcStep 10 10 100 100 0 0 init
    tooFast.voltage = 50 ∧ tooFast.voltage < 63 ∧
    validClk.voltage = 100 ∧ 63 ≤ validClk.voltage := by
  decide

/-- Certified integer threshold-crossing witness & explicit-Euler overshoot control:
    1. With `R = 2, C = 5 (τ = 10), dt = 2, V_in = 100, V_th = 50`, discrete RC
       remains `< 50` at substep 3 (`v = 48`) and crosses `≥ 50` at substep 4 (`v = 59`),
       while conserving `sourceDebit = voltage * C + jouleHeat + opticalEmit`.
    2. Negative control: when `dt = 25 > 2 * τ`, explicit RC overshoots `V_in = 100`
       (`v = 250 > 100`)! -/
theorem rc_crossing_and_overshoot_control :
    let init : RCState := ⟨0, 0, 0, 0, 0⟩
    let s3 := runSubsteps (rcStep 2 5 2 100 1 4) 3 init
    let s4 := runSubsteps (rcStep 2 5 2 100 1 4) 4 init
    let bad := rcStep 2 5 25 100 1 4 init
    s3.voltage < 50 ∧
    50 ≤ s4.voltage ∧
    s4.voltage ≤ 100 ∧
    s4.sourceDebit = s4.voltage * 5 + s4.jouleHeat + s4.opticalEmit ∧
    100 < bad.voltage := by
  decide

/-! ### Part 3 (§8.3.3 & §8.4): Substep Aliasing & Odd vs Even Inverter Ring Oscillators -/

/-- A 1 kHz signal spans 50 complete cycles per 50 ms world tick (100 half-cycles).
    Boundary-only sampling (`(w 0, w 100)`) sees `(false, false)` on BOTH
    constant-zero and 1 kHz square waves, even though the 1 kHz wave has 50 rising edges!
    Proved via `History.impossible`. -/
def constZeroWave (_sub : Nat) : Bool := false
def oneKhzWave (sub : Nat) : Bool := sub % 2 == 1

def risingEdges (w : Nat → Bool) : Nat → Nat
  | 0 => 0
  | k + 1 => risingEdges w k + (if !w k && w (k + 1) then 1 else 0)

theorem substep_aliasing_impossible :
    ¬ Sufficient (fun w : Nat → Bool => (w 0, w 100)) (fun w => risingEdges w 100) := by
  apply History.impossible
    (view := fun w : Nat → Bool => (w 0, w 100))
    (key := fun w : Nat → Bool => (w 0, w 100))
    (fun _ _ eq => eq)
    (a := constZeroWave) (b := oneKhzWave)
  · decide
  · decide

/-- Ring of `n` Boolean inverters (`n > 0`): gate `i` outputs `!state ((i + 1) % n)`. -/
def invRingStep (n : Nat) (hn : 0 < n) (s : Fin n → Bool) : Fin n → Bool :=
  fun i => !s ⟨(i.val + 1) % n, Nat.mod_lt _ hn⟩

/-- §8.4 Physical Ring Oscillator Theorem:
    An odd-length inverter ring (`2 * k + 1` inverters) has NO fixed point —
    every state strictly transitions (`invRingStep ≠ s`), forcing oscillation! -/
theorem odd_ring_oscillator_no_fixed_point (k : Nat) (s : Fin (2 * k + 1) → Bool) :
    invRingStep (2 * k + 1) (Nat.succ_pos _) s ≠ s := by
  intro hfix
  have hstep : ∀ j (hj : j < 2 * k + 1),
      s ⟨(j + 1) % (2 * k + 1), Nat.mod_lt _ (Nat.succ_pos _)⟩ = !s ⟨j, hj⟩ := by
    intro j hj
    have h := congrFun hfix ⟨j, hj⟩
    simp only [invRingStep] at h
    cases hb : s ⟨(j + 1) % (2 * k + 1), Nat.mod_lt _ (Nat.succ_pos _)⟩ <;>
      simp [hb] at h ⊢ <;> exact h
  have hparity : ∀ m (hm : m ≤ 2 * k + 1),
      s ⟨m % (2 * k + 1), Nat.mod_lt _ (Nat.succ_pos _)⟩ =
        if m % 2 = 0 then s ⟨0, Nat.succ_pos _⟩ else !s ⟨0, Nat.succ_pos _⟩ := by
    intro m hm
    induction m with
    | zero => simp
    | succ m ih =>
      have hm' : m < 2 * k + 1 := Nat.lt_of_succ_le hm
      have hprev := ih (Nat.le_of_lt hm')
      have hmod : m % (2 * k + 1) = m := Nat.mod_eq_of_lt hm'
      have hnext := hstep m hm'
      rw [hnext]
      simp only [hmod] at hprev
      rw [hprev]
      by_cases hev : m % 2 = 0
      · have hodd : (m + 1) % 2 ≠ 0 := by omega
        simp [hev, hodd]
      · have hev' : (m + 1) % 2 = 0 := by omega
        simp [hev, hev']
  have hfull := hparity (2 * k + 1) (Nat.le_refl _)
  have hmod0 : (2 * k + 1) % (2 * k + 1) = 0 := Nat.mod_self _
  have hodd : (2 * k + 1) % 2 ≠ 0 := by omega
  simp only [hmod0, hodd, ↓reduceIte] at hfull
  cases hb : s ⟨0, Nat.succ_pos _⟩ <;> simp at hfull

/-- Positive control for even ring (`2 * k + 2` inverters): admits a stable
    alternating fixed point (`i.val % 2 == 0`), contrasting with the odd ring! -/
theorem even_ring_has_fixed_point (k : Nat) :
    let n := 2 * k + 2
    let alt : Fin n → Bool := fun i => i.val % 2 == 0
    invRingStep n (Nat.succ_pos _) alt = alt := by
  dsimp only
  funext ⟨i, hi⟩
  unfold invRingStep
  dsimp only
  by_cases hlast : i + 1 < 2 * k + 2
  · rw [Nat.mod_eq_of_lt hlast]
    by_cases hev : i % 2 = 0
    · have h1 : (i + 1) % 2 ≠ 0 := by omega
      simp [hev, h1]
    · have h1 : (i + 1) % 2 = 0 := by omega
      simp [hev, h1]
  · have hieq : i = 2 * k + 1 := by omega
    subst hieq
    have hmod : (2 * k + 1 + 1) % (2 * k + 2) = 0 := Nat.mod_self _
    simp [hmod]

end WrelaVerify.SparseCircuitCert
