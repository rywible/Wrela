/- The Mathematics of Necessary Distinctions (Wrela Unifying Theory):
   Built directly on `WrelaVerify.History` (`Sufficient`, `impossible`, `advance`),
   `WrelaVerify.History.Discrimination` (`Adequate`), `WrelaVerify.HistoryJump`,
   and `WrelaVerify.RegionExchange` (`due`, `residue`).

   1. Permitted-Experiment Quotient (`ObsEquiv A H B`) & Fail-Closed Cache Soundness:
      - Equivalence relation, action/horizon/budget monotonicity, separating witnesses,
        `History.Sufficient` host cache soundness, and fail-closed 3-valued verdict
        (`provenEquiv` / `separated` / `unknown`).
      - Non-monotone widening & incomplete-search counterexamples mirroring the
        shuttered-toggle ambiguity pair (`PassiveA` equivalent for all `H, B`, yet
        `ActiveA` with `ToggleActuator` separates in 1 step; passive search returning
        `unknown` does NOT prove equivalence under `ActiveA`).
   2. Formal 257-Class Variable-Gate Trickle Lower Bound (`#177`):
      - Exact step refinement against `RegionExchange.due` / `RegionExchange.residue`
        and mass conservation (`massSrc + massDst = 1`).
      - Under fixed 257-tick open gate, all 257 initial credits collapse to 1 endpoint
        class (`endpoint = 1`).
      - Under variable single-tick gate closure, all 257 initial credits are pairwise
        distinguishable; every sufficient key is injective; no quotient with `< 257`
        classes exists (proved via constructive pigeonhole); fixed-gate cache proofs
        cannot be reused under widening (`History.impossible`).
   3. Procedure vs Answer-Only Artifact Separation:
      - Answer-only artifacts necessarily fail on flipped mechanisms (`History.impossible`),
        whereas diagnostic procedure artifacts succeed across all mechanisms iff they
        carry a separating permitted probe (`Discrimination.Adequate`). -/
import WrelaVerify.History
import WrelaVerify.Discrimination
import WrelaVerify.HistoryJump
import WrelaVerify.RegionExchange

namespace WrelaVerify.NecessaryDistinction
open WrelaVerify.History WrelaVerify.History.Discrimination WrelaVerify.RegionExchange

/-! ### Part 1: Permitted-Experiment Quotient & Fail-Closed Cache Soundness -/

/-- An abstract deterministic physical system equipped with permitted observations
    and non-negative action energy costs. -/
structure ExpSystem (S Act Obs : Type) where
  step : S → Act → S
  observe : S → Obs
  cost : Act → Nat

/-- Total physical energy cost of executing an action tape. -/
def traceCost {S Act Obs : Type} (sys : ExpSystem S Act Obs) : List Act → Nat
  | [] => 0
  | a :: as => sys.cost a + traceCost sys as

/-- Sequence of permitted observations emitted while executing an action tape from `s`
    (including the initial observation at step 0). -/
def runObs {S Act Obs : Type} (sys : ExpSystem S Act Obs) (s : S) : List Act → List Obs
  | [] => [sys.observe s]
  | a :: as => sys.observe s :: runObs sys (sys.step s a) as

/-- A tape is permitted under experiment domain `(A, H, B)` iff every action is allowed
    by `A`, its length is at most horizon `H`, and its total cost is at most budget `B`. -/
def PermittedTape {S Act Obs : Type} (sys : ExpSystem S Act Obs)
    (A : Act → Prop) (H B : Nat) (xs : List Act) : Prop :=
  (∀ a ∈ xs, A a) ∧ xs.length ≤ H ∧ traceCost sys xs ≤ B

/-- Bounded observational equivalence relative to permitted action set `A`,
    horizon `H`, and cost budget `B`. -/
def ObsEquiv {S Act Obs : Type} (sys : ExpSystem S Act Obs)
    (A : Act → Prop) (H B : Nat) (s1 s2 : S) : Prop :=
  ∀ xs : List Act, PermittedTape sys A H B xs → runObs sys s1 xs = runObs sys s2 xs

/-- A concrete separating witness within `(A, H, B)` proving `s1` and `s2` are
    operationally distinct. -/
structure SepWitness {S Act Obs : Type} (sys : ExpSystem S Act Obs)
    (A : Act → Prop) (H B : Nat) (s1 s2 : S) where
  tape : List Act
  permitted : PermittedTape sys A H B tape
  diverges : runObs sys s1 tape ≠ runObs sys s2 tape

/-- Three-valued host equivalence verdict strictly separating a bounded equivalence
    proof from an incomplete/bounded search (`unknown`). -/
inductive EquivVerdict {S Act Obs : Type} (sys : ExpSystem S Act Obs)
    (A : Act → Prop) (H B : Nat) (s1 s2 : S) where
  | provenEquiv (proof : ObsEquiv sys A H B s1 s2)
  | separated (witness : SepWitness sys A H B s1 s2)
  | unknown (searchedPaths maxSteps : Nat)

/-- Fail-closed host cache merge admission: admits ONLY `.provenEquiv`, rejecting
    BOTH `.separated` and `.unknown`. -/
def cacheAdmit {S Act Obs : Type} {sys : ExpSystem S Act Obs}
    {A : Act → Prop} {H B : Nat} {s1 s2 : S} :
    EquivVerdict sys A H B s1 s2 → Bool
  | .provenEquiv _ => true
  | .separated _ => false
  | .unknown _ _ => false

/-- `ObsEquiv` is an equivalence relation on states for every `(A, H, B)`. -/
theorem obsEquiv_is_equivalence {S Act Obs : Type} (sys : ExpSystem S Act Obs)
    (A : Act → Prop) (H B : Nat) :
    (∀ s, ObsEquiv sys A H B s s) ∧
    (∀ s1 s2, ObsEquiv sys A H B s1 s2 → ObsEquiv sys A H B s2 s1) ∧
    (∀ s1 s2 s3, ObsEquiv sys A H B s1 s2 → ObsEquiv sys A H B s2 s3 →
      ObsEquiv sys A H B s1 s3) :=
  ⟨fun _ _ _ => rfl,
   fun _ _ h xs hp => (h xs hp).symm,
   fun _ _ _ h12 h23 xs hp => (h12 xs hp).trans (h23 xs hp)⟩

/-- Domain monotonicity: widening permitted actions (`A1 ⊆ A2`), horizon (`H1 ≤ H2`),
    or budget (`B1 ≤ B2`) refines (strengthens) `ObsEquiv`. -/
theorem obsEquiv_mono {S Act Obs : Type} (sys : ExpSystem S Act Obs)
    {A1 A2 : Act → Prop} {H1 H2 B1 B2 : Nat} {s1 s2 : S}
    (hA : ∀ a, A1 a → A2 a) (hH : H1 ≤ H2) (hB : B1 ≤ B2)
    (heq : ObsEquiv sys A2 H2 B2 s1 s2) :
    ObsEquiv sys A1 H1 B1 s1 s2 := by
  intro xs ⟨hmem, hlen, hcost⟩
  exact heq xs ⟨fun a ha => hA a (hmem a ha), Nat.le_trans hlen hH, Nat.le_trans hcost hB⟩

/-- Contrapositive monotonicity: any separating witness in a narrower domain remains
    a valid separating witness (with the exact same tape) in every widened domain. -/
theorem sepWitness_lifts_widening {S Act Obs : Type} (sys : ExpSystem S Act Obs)
    {A1 A2 : Act → Prop} {H1 H2 B1 B2 : Nat} {s1 s2 : S}
    (hA : ∀ a, A1 a → A2 a) (hH : H1 ≤ H2) (hB : B1 ≤ B2)
    (w : SepWitness sys A1 H1 B1 s1 s2) :
    ∃ w' : SepWitness sys A2 H2 B2 s1 s2, w'.tape = w.tape :=
  ⟨⟨w.tape,
    ⟨fun a ha => hA a (w.permitted.1 a ha),
     Nat.le_trans w.permitted.2.1 hH,
     Nat.le_trans w.permitted.2.2 hB⟩,
    w.diverges⟩, rfl⟩

/-- Every separating witness refutes `ObsEquiv` on the same domain. -/
theorem sepWitness_refutes_obsEquiv {S Act Obs : Type} (sys : ExpSystem S Act Obs)
    {A : Act → Prop} {H B : Nat} {s1 s2 : S}
    (w : SepWitness sys A H B s1 s2) :
    ¬ ObsEquiv sys A H B s1 s2 :=
  fun heq => w.diverges (heq w.tape w.permitted)

/-- Connecting `SepWitness` to `History.impossible`: NO deterministic key (nor any
    post-processing of a key) that merges `s1` and `s2` can be `Sufficient` for the
    permitted observation trace of `w.tape`. -/
theorem sepWitness_refutes_key_sufficiency {S Act Obs K K' : Type}
    (sys : ExpSystem S Act Obs) {A : Act → Prop} {H B : Nat} {s1 s2 : S}
    (w : SepWitness sys A H B s1 s2)
    (baseKey : S → K) (derivedKey : S → K')
    (hmerge : baseKey s1 = baseKey s2)
    (hfactor : Sufficient baseKey derivedKey) :
    ¬ Sufficient derivedKey (fun s => runObs sys s w.tape) :=
  History.impossible derivedKey hfactor (a := s1) (b := s2) hmerge w.diverges

/-- Host cache key soundness via `History.Sufficient`: if equal cache keys imply
    `ObsEquiv sys A H B`, then `key` is `Sufficient` for EVERY permitted observation
    trace AND for EVERY deterministic consumer `post` of that trace. -/
theorem hostCacheKey_sufficient {S Act Obs K Y : Type} (sys : ExpSystem S Act Obs)
    (A : Act → Prop) (H B : Nat) (key : S → K)
    (hsound : ∀ s1 s2, key s1 = key s2 → ObsEquiv sys A H B s1 s2)
    (xs : List Act) (hperm : PermittedTape sys A H B xs) (post : List Obs → Y) :
    Sufficient key (fun s => runObs sys s xs) ∧
    Sufficient key (fun s => post (runObs sys s xs)) := by
  have hobs : Sufficient key (fun s => runObs sys s xs) :=
    fun s1 s2 hk => hsound s1 s2 hk xs hperm
  exact ⟨hobs, History.Sufficient.trans hobs (fun _ _ h => congrArg post h)⟩

/-- Fail-closed admission soundness: `cacheAdmit v = true` implies a genuine
    `ObsEquiv` proof. -/
theorem cacheAdmit_fail_closed_sound {S Act Obs : Type} {sys : ExpSystem S Act Obs}
    {A : Act → Prop} {H B : Nat} {s1 s2 : S}
    (v : EquivVerdict sys A H B s1 s2) (hadmit : cacheAdmit v = true) :
    ObsEquiv sys A H B s1 s2 := by
  cases v with
  | provenEquiv h => exact h
  | separated _ => simp [cacheAdmit] at hadmit
  | unknown _ _ => simp [cacheAdmit] at hadmit

/-- Fail-closed rejection: BOTH `.separated` and `.unknown` are strictly rejected. -/
theorem cacheAdmit_rejects_unknown_and_separated {S Act Obs : Type} {sys : ExpSystem S Act Obs}
    {A : Act → Prop} {H B : Nat} {s1 s2 : S}
    (w : SepWitness sys A H B s1 s2) (n m : Nat) :
    cacheAdmit (EquivVerdict.separated w) = false ∧
    cacheAdmit (EquivVerdict.unknown (sys := sys) (A := A) (H := H) (B := B)
      (s1 := s1) (s2 := s2) n m) = false :=
  ⟨rfl, rfl⟩

/-- Bridge to `History.advance`: if a `Policy` checks and observes solely through
    `sys.observe`, then two states with `ObsEquiv sys A H B` produce identical
    observation histories, detector states, and stop reasons across EVERY permitted tape. -/
theorem obsEquiv_preserves_history_observations {S Act Obs D F R : Type}
    (sys : ExpSystem S Act Obs) (A : Act → Prop) (H B : Nat)
    (obsCheck : Obs → Obs → Option F)
    (obsDetect : D → Obs → Obs → D × List R)
    (d0 : D) (s1 s2 : S) (heq : ObsEquiv sys A H B s1 s2)
    (xs : List Act) (hperm : PermittedTape sys A H B xs) :
    let pol : Policy S D F R :=
      ⟨fun a b => obsCheck (sys.observe a) (sys.observe b),
       fun d a b => obsDetect d (sys.observe a) (sys.observe b)⟩
    let c1 := History.advance pol sys.step ⟨⟨s1, d0, []⟩, [], []⟩ xs
    let c2 := History.advance pol sys.step ⟨⟨s2, d0, []⟩, [], []⟩ xs
    c1.state.detector = c2.state.detector ∧
    c1.reasons = c2.reasons ∧
    c1.state.committedRev.map sys.observe = c2.state.committedRev.map sys.observe := by
  have hgen : ∀ (xs : List Act) (a b : S) (d : D) (com1 com2 seen1 seen2 : List S)
      (reas : List (F ⊕ R)),
      com1.map sys.observe = com2.map sys.observe →
      runObs sys a xs = runObs sys b xs →
      let pol : Policy S D F R :=
        ⟨fun x y => obsCheck (sys.observe x) (sys.observe y),
         fun det x y => obsDetect det (sys.observe x) (sys.observe y)⟩
      let r1 := History.advance pol sys.step ⟨⟨a, d, com1⟩, seen1, reas⟩ xs
      let r2 := History.advance pol sys.step ⟨⟨b, d, com2⟩, seen2, reas⟩ xs
      r1.state.detector = r2.state.detector ∧
      r1.reasons = r2.reasons ∧
      r1.state.committedRev.map sys.observe = r2.state.committedRev.map sys.observe := by
    intro ys
    induction ys with
    | nil =>
      intro a b d com1 com2 seen1 seen2 reas hcom _
      exact ⟨rfl, rfl, hcom⟩
    | cons act rest ih =>
      intro a b d com1 com2 seen1 seen2 reas hcom hrun
      simp only [runObs, List.cons.injEq] at hrun
      obtain ⟨hobs0, htail⟩ := hrun
      have hobs1 : sys.observe (sys.step a act) = sys.observe (sys.step b act) := by
        cases rest with
        | nil =>
          simp only [runObs, List.cons.injEq] at htail
          exact htail.1
        | cons _ _ =>
          simp only [runObs, List.cons.injEq] at htail
          exact htail.1
      dsimp only [History.advance]
      cases reas with
      | cons r rs =>
        simp only [List.isEmpty_cons, Bool.false_eq_true, ↓reduceIte]
        exact ⟨trivial, trivial, hcom⟩
      | nil =>
        simp only [List.isEmpty_nil, ↓reduceIte, FirstStop.push, History.accept]
        rw [hobs0, hobs1]
        cases hchk : obsCheck (sys.observe b) (sys.observe (sys.step b act)) with
        | some f =>
          simp only
          have h1 := History.sealed
            ⟨fun x y => obsCheck (sys.observe x) (sys.observe y),
             fun det x y => obsDetect det (sys.observe x) (sys.observe y)⟩
            sys.step ⟨⟨a, d, com1⟩, sys.step a act :: seen1, [Sum.inl f]⟩ (by simp) rest
          have h2 := History.sealed
            ⟨fun x y => obsCheck (sys.observe x) (sys.observe y),
             fun det x y => obsDetect det (sys.observe x) (sys.observe y)⟩
            sys.step ⟨⟨b, d, com2⟩, sys.step b act :: seen2, [Sum.inl f]⟩ (by simp) rest
          rw [h1, h2]
          exact ⟨rfl, rfl, hcom⟩
        | none =>
          simp only
          have hcom' : (sys.step a act :: com1).map sys.observe =
              (sys.step b act :: com2).map sys.observe := by
            simp only [List.map_cons, hobs1, hcom]
          exact ih (sys.step a act) (sys.step b act)
            (obsDetect d (sys.observe b) (sys.observe (sys.step b act))).1
            (sys.step a act :: com1) (sys.step b act :: com2)
            (sys.step a act :: seen1) (sys.step b act :: seen2)
            ((obsDetect d (sys.observe b) (sys.observe (sys.step b act))).2.map Sum.inr)
            hcom' htail
  exact hgen xs s1 s2 d0 [] [] [] [] [] rfl (heq xs hperm)

/-- Energy lower-bound equivalence (`BoundedEquivalenceReason::BelowUniversalSeparatingEnergyLowerBound`):
    if every permitted tape that separates `s1` and `s2` costs strictly more than `B`,
    then `ObsEquiv sys A H B s1 s2` holds. -/
theorem budget_below_lower_bound_equiv {S Act Obs : Type} (sys : ExpSystem S Act Obs)
    (A : Act → Prop) (H B : Nat) (s1 s2 : S)
    (hlb : ∀ xs, (∀ a ∈ xs, A a) → xs.length ≤ H →
      runObs sys s1 xs ≠ runObs sys s2 xs → B < traceCost sys xs) :
    ObsEquiv sys A H B s1 s2 := by
  intro xs ⟨hmem, hlen, hcost⟩
  by_cases heq : runObs sys s1 xs = runObs sys s2 xs
  · exact heq
  · have hlt := hlb xs hmem hlen heq
    omega

/-! #### Concrete Shuttered-Toggle Widening & Incomplete-Search Counterexample (`bb2b60a0`) -/

inductive MillCause where
  | restrictedInlet
  | lowHeadpond
  deriving Repr, DecidableEq

structure MillState where
  cause : MillCause
  shuttered : Bool
  toggled : Bool
  lastProbe : Nat  -- 0 = local, 1 = upstream, 2 = toggle
  deriving Repr, DecidableEq

inductive MillAct where
  | inspectLocal
  | inspectUpstream
  | toggleActuator
  deriving Repr, DecidableEq

/-- Exact shuttered-mill observation model:
    - Local inspection observes low RPM (`100`) identically for both causes until toggled.
    - Upstream inspection observes `150` (shuttered constant) when `shuttered = true`,
      or `800` vs `200` when unshuttered.
    - `toggleActuator` opens the inlet valve: if `cause = restrictedInlet`, RPM jumps to
      `900`; if `cause = lowHeadpond`, RPM remains `100`! -/
def millObserve (s : MillState) : Nat :=
  match s.lastProbe with
  | 1 => if s.shuttered then 150 else match s.cause with
         | .restrictedInlet => 800
         | .lowHeadpond => 200
  | 2 => if s.toggled then match s.cause with
         | .restrictedInlet => 900
         | .lowHeadpond => 100
         else 100
  | _ => if s.toggled then match s.cause with
         | .restrictedInlet => 900
         | .lowHeadpond => 100
         else 100

def millStep (s : MillState) : MillAct → MillState
  | .inspectLocal => { s with lastProbe := 0 }
  | .inspectUpstream => { s with lastProbe := 1 }
  | .toggleActuator => { s with toggled := !s.toggled, lastProbe := 2 }

def millCost : MillAct → Nat
  | .inspectLocal => 3
  | .inspectUpstream => 10
  | .toggleActuator => 15

def millSys : ExpSystem MillState MillAct Nat :=
  ⟨millStep, millObserve, millCost⟩

def PassiveMillA (a : MillAct) : Prop :=
  a = .inspectLocal ∨ a = .inspectUpstream

def ActiveMillA (_ : MillAct) : Prop := True

def shutteredInlet : MillState := ⟨.restrictedInlet, true, false, 0⟩
def shutteredHeadpond : MillState := ⟨.lowHeadpond, true, false, 0⟩

/-- Under shuttered passive-only observations (`PassiveMillA`), `restrictedInlet` and
    `lowHeadpond` are observationally equivalent across EVERY horizon `H` and budget `B`. -/
theorem shuttered_passive_equiv (H B : Nat) :
    ObsEquiv millSys PassiveMillA H B shutteredInlet shutteredHeadpond := by
  have hgen : ∀ (xs : List MillAct) (p : Nat),
      (∀ a ∈ xs, PassiveMillA a) →
      runObs millSys ⟨.restrictedInlet, true, false, p⟩ xs =
      runObs millSys ⟨.lowHeadpond, true, false, p⟩ xs := by
    intro xs
    induction xs with
    | nil =>
      intro p _
      cases p with
      | zero => rfl
      | succ p' =>
        cases p' with
        | zero => rfl
        | succ p'' =>
          cases p'' <;> rfl
    | cons a as ih =>
      intro p hmem
      have ha : PassiveMillA a := hmem a (List.mem_cons_self ..)
      have hrest : ∀ x ∈ as, PassiveMillA x := fun x hx => hmem x (List.mem_cons_of_mem _ hx)
      have hobs : millObserve ⟨.restrictedInlet, true, false, p⟩ =
                  millObserve ⟨.lowHeadpond, true, false, p⟩ := by
        cases p with
        | zero => rfl
        | succ p' =>
          cases p' with
          | zero => rfl
          | succ p'' =>
            cases p'' <;> rfl
      rcases ha with rfl | rfl
      · change millObserve _ :: runObs millSys ⟨.restrictedInlet, true, false, 0⟩ as =
               millObserve _ :: runObs millSys ⟨.lowHeadpond, true, false, 0⟩ as
        rw [hobs, ih 0 hrest]
      · change millObserve _ :: runObs millSys ⟨.restrictedInlet, true, false, 1⟩ as =
               millObserve _ :: runObs millSys ⟨.lowHeadpond, true, false, 1⟩ as
        rw [hobs, ih 1 hrest]
  intro xs hperm
  exact hgen xs 0 hperm.1

/-- Non-monotone widening counterexample (`bb2b60a0`): widening from `PassiveMillA`
    to `ActiveMillA` (adding `toggleActuator`, cost 15) BREAKS observational equivalence!
    `[toggleActuator]` is a valid 1-step `SepWitness` (`[100, 900] ≠ [100, 100]`), so
    any passive-domain equivalence proof is INVALID under `ActiveMillA`. -/
theorem shuttered_toggle_widening_counterexample (H B : Nat) (hH : 1 ≤ H) (hB : 15 ≤ B) :
    ObsEquiv millSys PassiveMillA H B shutteredInlet shutteredHeadpond ∧
    ¬ ObsEquiv millSys ActiveMillA H B shutteredInlet shutteredHeadpond ∧
    ∃ w : SepWitness millSys ActiveMillA H B shutteredInlet shutteredHeadpond,
      w.tape = [.toggleActuator] := by
  have hpass := shuttered_passive_equiv H B
  let w : SepWitness millSys ActiveMillA H B shutteredInlet shutteredHeadpond :=
    ⟨[.toggleActuator],
     ⟨fun _ _ => trivial, hH, by dsimp [traceCost, millSys, millCost]; omega⟩,
     by decide⟩
  exact ⟨hpass, sepWitness_refutes_obsEquiv millSys w, ⟨w, rfl⟩⟩

/-- Incomplete-search counterexample: a passive-only witness searcher finds NO witness
    on `(shutteredInlet, shutteredHeadpond)` and returns `.unknown`, yet `ActiveMillA`
    is NOT equivalent — proving why `.unknown` MUST fail closed (`cacheAdmit = false`). -/
theorem incomplete_search_not_equiv_counterexample :
    let v : EquivVerdict millSys ActiveMillA 4 30 shutteredInlet shutteredHeadpond :=
      .unknown 16 4
    cacheAdmit v = false ∧
    ¬ ObsEquiv millSys ActiveMillA 4 30 shutteredInlet shutteredHeadpond :=
  ⟨rfl, (shuttered_toggle_widening_counterexample 4 30 (by omega) (by omega)).2.1⟩

/-! ### Part 2: Formal 257-Class Variable-Gate Trickle Lower Bound (`#177`) -/

/-- Exact state of a 1-unit subquantum `1/D` trickle across a single gated face. -/
structure TrickleState where
  massSrc : Nat
  massDst : Nat
  credit : Nat
  deriving Repr, DecidableEq

/-- One tick of the gated `1/D` trickle matching `std/world_regions.Wrela:9-15`
    (`RegionExchange.due` / `RegionExchange.residue`) and `mill_ambiguity.rs:2071-2090`.
    On tick `tickNo`, if `massSrc > 0`, computes `offer = due massSrc credit 1 D` and
    `rem = residue massSrc credit 1 D`. If `closeTick ≠ some tickNo`, the offer transfers
    to `massDst`; if closed, the offer is rejected without debiting `massSrc`. -/
def trickleTick (D : Nat) (closeTick : Option Nat) (tickNo : Nat) (st : TrickleState) : TrickleState :=
  if st.massSrc = 0 then st
  else
    let offer := RegionExchange.due st.massSrc st.credit 1 D
    let rem := RegionExchange.residue st.massSrc st.credit 1 D
    let accepted := if closeTick = some tickNo then 0 else offer
    { massSrc := st.massSrc - accepted
      massDst := st.massDst + accepted
      credit := rem }

/-- Run `k` ticks (`1, 2, ..., k`) of the gated `1/D` trickle starting from
    `(massSrc = 1, massDst = 0, credit = c)`. -/
def trickleRun (D : Nat) (closeTick : Option Nat) (c : Nat) : Nat → TrickleState
  | 0 => ⟨1, 0, c⟩
  | k + 1 => trickleTick D closeTick (k + 1) (trickleRun D closeTick c k)

/-- Endpoint delivered mass after `D` ticks (`0` or `1`). -/
def trickleEndpoint (D : Nat) (closeTick : Option Nat) (c : Nat) : Nat :=
  (trickleRun D closeTick c D).massDst

/-- Exact correspondence between a 1-unit `trickleTick` step and `RegionExchange.due` /
    `RegionExchange.residue`: with `massSrc = 1` and `c < D`, `due 1 c 1 D = 1` iff
    `c + 1 = D`, and `residue 1 c 1 D = if c + 1 = D then 0 else c + 1`. -/
theorem trickle_step_matches_regionExchange (D c : Nat) (hc : c < D) :
    RegionExchange.due 1 c 1 D = (if c + 1 = D then 1 else 0) ∧
    RegionExchange.residue 1 c 1 D = (if c + 1 = D then 0 else c + 1) := by
  unfold RegionExchange.due RegionExchange.residue
  simp only [Nat.one_mul, show (1 : Nat) > 0 by omega, ↓reduceIte]
  rw [Nat.add_comm 1 c]
  by_cases h : c + 1 = D
  · simp [h, Nat.div_self (by omega : 0 < D), Nat.mod_self]
  · simp [h, Nat.div_eq_of_lt (by omega : c + 1 < D), Nat.mod_eq_of_lt (by omega : c + 1 < D)]

/-- Exact mass conservation (`massSrc + massDst = 1`) and credit bound (`credit < D`)
    at EVERY tick `k` for ANY gate schedule `closeTick`. -/
theorem trickle_conserves_mass (D : Nat) (hD : 2 ≤ D) (closeTick : Option Nat)
    (c : Nat) (hc : c < D) (k : Nat) :
    (trickleRun D closeTick c k).massSrc + (trickleRun D closeTick c k).massDst = 1 ∧
    (trickleRun D closeTick c k).credit < D := by
  induction k with
  | zero => exact ⟨rfl, hc⟩
  | succ k ih =>
    unfold trickleRun trickleTick
    by_cases hz : (trickleRun D closeTick c k).massSrc = 0
    · rw [ite_eq_left hz]; exact ih
    · rw [ite_eq_right hz]
      have hsrc : (trickleRun D closeTick c k).massSrc = 1 := by omega
      have hdst : (trickleRun D closeTick c k).massDst = 0 := by omega
      obtain ⟨hdue, hres⟩ := trickle_step_matches_regionExchange D (trickleRun D closeTick c k).credit ih.2
      rw [hsrc, hdst, hdue, hres]
      by_cases hhit : (trickleRun D closeTick c k).credit + 1 = D
      · simp only [hhit, ↓reduceIte]
        by_cases hcl : closeTick = some (k + 1)
        · rw [ite_eq_left hcl]; omega
        · rw [ite_eq_right hcl]; omega
      · simp only [hhit, ↓reduceIte]
        by_cases hcl : closeTick = some (k + 1)
        · rw [ite_eq_left hcl]; omega
        · rw [ite_eq_right hcl]; omega

/-- Open-gate exact trajectory: with `closeTick = none`, credit `c < D` stays undelivered
    for ticks `0 .. D - c - 1` (`credit = c + k`), delivers on tick `D - c`, and remains
    delivered (`massSrc = 0, massDst = 1, credit = 0`) for all `k ≥ D - c`. -/
theorem trickle_open_exact (D : Nat) (_hD : 2 ≤ D) (c : Nat) (hc : c < D) (k : Nat) :
    trickleRun D none c k =
      if k < D - c then ⟨1, 0, c + k⟩ else ⟨0, 1, 0⟩ := by
  induction k with
  | zero =>
    simp [trickleRun, show 0 < D - c by omega]
  | succ k ih =>
    unfold trickleRun
    rw [ih]
    by_cases hlt : k < D - c
    · rw [ite_eq_left hlt]
      unfold trickleTick
      simp only [show (1 : Nat) ≠ 0 by omega, ↓reduceIte]
      obtain ⟨hdue, hres⟩ := trickle_step_matches_regionExchange D (c + k) (by omega)
      rw [hdue, hres]
      have hne : (none : Option Nat) ≠ some (k + 1) := by simp
      rw [ite_eq_right hne]
      by_cases hhit : c + k + 1 = D
      · simp only [hhit, ↓reduceIte, show ¬ (k + 1 < D - c) by omega]
      · simp only [hhit, ↓reduceIte]
        simp only [show k + 1 < D - c by omega, ↓reduceIte, Nat.add_assoc]
    · rw [ite_eq_right hlt, ite_eq_right (by omega : ¬ (k + 1 < D - c))]
      rfl

/-- Fixed-gate collapse: under a fixed `D`-tick open gate (`closeTick = none`), EVERY
    initial credit `c : Fin D` delivers `1` unit at tick `D`, collapsing all `D` states
    into a single endpoint equivalence class! -/
theorem trickle_fixed_gate_collapses (D : Nat) (hD : 2 ≤ D) (c1 c2 : Fin D) :
    trickleEndpoint D none c1.val = 1 ∧
    trickleEndpoint D none c1.val = trickleEndpoint D none c2.val := by
  unfold trickleEndpoint
  rw [trickle_open_exact D hD c1.val c1.isLt D, trickle_open_exact D hD c2.val c2.isLt D]
  have h1 : ¬ (D < D - c1.val) := by omega
  have h2 : ¬ (D < D - c2.val) := by omega
  rw [ite_eq_right h1, ite_eq_right h2]
  exact ⟨rfl, rfl⟩

/-- Exact trajectory when closing the gate on a single chosen tick `t` (`1 ≤ t ≤ D`):
    - If `t = D - c`: the offer at tick `D - c` is rejected and `credit` resets to `0`,
      so for `D - c ≤ k ≤ D`, `massDst = 0` and `credit = k - (D - c) < D`!
    - If `t ≠ D - c`: the gate is open at tick `D - c`, so the trajectory matches the
      open gate and delivers `massDst = 1` at tick `D`! -/
theorem trickle_close_exact (D : Nat) (_hD : 2 ≤ D) (c t : Nat) (hc : c < D)
    (ht1 : 1 ≤ t) (ht2 : t ≤ D) :
    trickleEndpoint D (some t) c = if t = D - c then 0 else 1 := by
  by_cases hmatch : t = D - c
  · rw [ite_eq_left hmatch]
    have htraj : ∀ k, k ≤ D →
        trickleRun D (some (D - c)) c k =
          if k < D - c then ⟨1, 0, c + k⟩ else ⟨1, 0, k - (D - c)⟩ := by
      intro k hk
      induction k with
      | zero =>
        simp [trickleRun, show 0 < D - c by omega]
      | succ k ih =>
        unfold trickleRun
        rw [ih (by omega)]
        by_cases hlt : k < D - c
        · rw [ite_eq_left hlt]
          unfold trickleTick
          simp only [show (1 : Nat) ≠ 0 by omega, ↓reduceIte]
          obtain ⟨hdue, hres⟩ := trickle_step_matches_regionExchange D (c + k) (by omega)
          rw [hdue, hres]
          by_cases hhit : c + k + 1 = D
          · have htk : (some (D - c) : Option Nat) = some (k + 1) := by congr 1; omega
            simp only [hhit, htk, ↓reduceIte, show ¬ (k + 1 < D - c) by omega,
              show k + 1 - (D - c) = 0 by omega]
          · have htk : (some (D - c) : Option Nat) ≠ some (k + 1) := by
              intro h; injection h with h'; omega
            simp only [hhit, htk, ↓reduceIte]
            simp only [show k + 1 < D - c by omega, ↓reduceIte, Nat.add_assoc]
        · rw [ite_eq_right hlt, ite_eq_right (by omega : ¬ (k + 1 < D - c))]
          unfold trickleTick
          simp only [show (1 : Nat) ≠ 0 by omega, ↓reduceIte]
          have hcredLt : k - (D - c) < D := by omega
          have hnotHit : k - (D - c) + 1 ≠ D := by omega
          obtain ⟨hdue, hres⟩ := trickle_step_matches_regionExchange D (k - (D - c)) hcredLt
          rw [hdue, hres]
          simp only [hnotHit, ↓reduceIte]
          have hacc0 : (if (some (D - c) : Option Nat) = some (k + 1) then 0 else 0) = 0 := by
            split <;> rfl
          simp only [hacc0, show k - (D - c) + 1 = k + 1 - (D - c) by omega]
    unfold trickleEndpoint
    rw [hmatch, htraj D (Nat.le_refl D), ite_eq_right (by omega : ¬ (D < D - c))]
  · rw [ite_eq_right hmatch]
    have htraj : ∀ k, k ≤ D →
        trickleRun D (some t) c k =
          if k < D - c then ⟨1, 0, c + k⟩ else ⟨0, 1, 0⟩ := by
      intro k hk
      induction k with
      | zero =>
        simp [trickleRun, show 0 < D - c by omega]
      | succ k ih =>
        unfold trickleRun
        rw [ih (by omega)]
        by_cases hlt : k < D - c
        · rw [ite_eq_left hlt]
          unfold trickleTick
          simp only [show (1 : Nat) ≠ 0 by omega, ↓reduceIte]
          obtain ⟨hdue, hres⟩ := trickle_step_matches_regionExchange D (c + k) (by omega)
          rw [hdue, hres]
          by_cases hhit : c + k + 1 = D
          · have htk : (some t : Option Nat) ≠ some (k + 1) := by
              intro h; injection h with h'; omega
            simp only [hhit, htk, ↓reduceIte, show ¬ (k + 1 < D - c) by omega]
          · simp only [hhit, ↓reduceIte]
            have hacc0 : (if (some t : Option Nat) = some (k + 1) then 0 else 0) = 0 := by
              split <;> rfl
            simp only [hacc0, show k + 1 < D - c by omega, ↓reduceIte, Nat.add_assoc]
        · rw [ite_eq_right hlt, ite_eq_right (by omega : ¬ (k + 1 < D - c))]
          rfl
    unfold trickleEndpoint
    rw [htraj D (Nat.le_refl D), ite_eq_right (by omega : ¬ (D < D - c))]

/-- Variable-gate pairwise distinguishability: for ANY `D ≥ 2` and ANY two distinct
    initial credits `c1 ≠ c2 : Fin D`, closing the gate at tick `t = D - c1.val`
    (`1 ≤ t ≤ D`) strictly distinguishes them (`0 ≠ 1`). -/
theorem trickle_variable_gate_separates_all (D : Nat) (hD : 2 ≤ D) (c1 c2 : Fin D)
    (hne : c1 ≠ c2) :
    ∃ t : Nat, 1 ≤ t ∧ t ≤ D ∧
      trickleEndpoint D (some t) c1.val ≠ trickleEndpoint D (some t) c2.val := by
  refine ⟨D - c1.val, by omega, by omega, ?_⟩
  rw [trickle_close_exact D hD c1.val (D - c1.val) c1.isLt (by omega) (by omega),
      trickle_close_exact D hD c2.val (D - c1.val) c2.isLt (by omega) (by omega)]
  have h1 : D - c1.val = D - c1.val := rfl
  have h2 : D - c1.val ≠ D - c2.val := by
    intro heq
    apply hne
    exact Fin.ext (by omega)
  rw [ite_eq_left h1, ite_eq_right h2]
  decide

/-- Every cache key `key : Fin 257 → K` that is `History.Sufficient` for the variable-gate
    257-tick trickle endpoint MUST be injective on all 257 credit states! -/
theorem trickle_257_key_injective {K : Type} (key : Fin 257 → K)
    (hsuff : ∀ t : Nat, 1 ≤ t → t ≤ 257 →
      Sufficient key (fun c : Fin 257 => trickleEndpoint 257 (some t) c.val)) :
    ∀ c1 c2 : Fin 257, key c1 = key c2 → c1 = c2 := by
  intro c1 c2 hk
  by_cases h : c1 = c2
  · exact h
  · obtain ⟨t, ht1, ht2, hdiff⟩ := trickle_variable_gate_separates_all 257 (by omega) c1 c2 h
    exact False.elim (hdiff (hsuff t ht1 ht2 c1 c2 hk))

/-- Constructive pigeonhole helper: a `Nodup` list whose elements all lie in `l2`
    has length at most `l2.length`. -/
private theorem nodup_subset_length_le {α : Type} [DecidableEq α] :
    ∀ (l1 l2 : List α), l1.Nodup → (∀ x ∈ l1, x ∈ l2) → l1.length ≤ l2.length
  | [], _, _, _ => Nat.zero_le _
  | a :: as, l2, hnd, hsub => by
    rw [List.nodup_cons] at hnd
    have ha : a ∈ l2 := hsub a (List.mem_cons_self ..)
    have hsub' : ∀ x ∈ as, x ∈ l2.erase a := by
      intro x hx
      have hne : x ≠ a := fun h => hnd.1 (h ▸ hx)
      have hx2 : x ∈ l2 := hsub x (List.mem_cons_of_mem _ hx)
      exact (List.mem_erase_of_ne hne).mpr hx2
    have ih := nodup_subset_length_le as (l2.erase a) hnd.2 hsub'
    have herase : (l2.erase a).length + 1 = l2.length := by
      have := List.length_erase_of_mem ha
      have hpos : 0 < l2.length := List.length_pos_of_mem ha
      omega
    simp only [List.length_cons]
    omega

private theorem nodup_map_of_inj {α β : Type} (f : α → β)
    (hinj : ∀ x y, f x = f y → x = y) :
    ∀ l : List α, l.Nodup → (l.map f).Nodup
  | [], _ => List.nodup_nil
  | a :: as, hnd => by
    rw [List.nodup_cons] at hnd
    rw [List.map_cons, List.nodup_cons]
    refine ⟨?_, nodup_map_of_inj f hinj as hnd.2⟩
    intro hmem
    rw [List.mem_map] at hmem
    obtain ⟨x, hx, hfx⟩ := hmem
    have hxa : x = a := hinj x a hfx
    exact hnd.1 (hxa ▸ hx)

/-- Formal 257-Class Lower Bound (`#177`): NO quotient key into `Fin m` with `m < 257`
    can be `History.Sufficient` for the variable-gate `1/257` trickle! -/
theorem trickle_257_no_fewer_than_257_classes (m : Nat) (hm : m < 257)
    (key : Fin 257 → Fin m) :
    ¬ (∀ t : Nat, 1 ≤ t → t ≤ 257 →
      Sufficient key (fun c : Fin 257 => trickleEndpoint 257 (some t) c.val)) := by
  intro hsuff
  have hinj := trickle_257_key_injective key hsuff
  have hnd : ((List.finRange 257).map key).Nodup :=
    nodup_map_of_inj key hinj (List.finRange 257) (List.nodup_finRange 257)
  have hsub : ∀ x ∈ (List.finRange 257).map key, x ∈ List.finRange m :=
    fun x _ => List.mem_finRange x
  have hle := nodup_subset_length_le ((List.finRange 257).map key) (List.finRange m) hnd hsub
  simp only [List.length_map, List.length_finRange] at hle
  omega

/-- Fixed-gate cache invalidation under widening (`History.impossible`): the 1-class
    constant cache key `fun _ => ()` IS `Sufficient` for the fixed 257-tick open gate,
    yet FAILS `Sufficient` once single-tick gate closure is permitted! -/
theorem trickle_fixed_gate_cache_invalid_under_widening :
    let constKey : Fin 257 → Unit := fun _ => ()
    Sufficient constKey (fun c : Fin 257 => trickleEndpoint 257 none c.val) ∧
    ∃ t : Nat, 1 ≤ t ∧ t ≤ 257 ∧
      ¬ Sufficient constKey (fun c : Fin 257 => trickleEndpoint 257 (some t) c.val) := by
  refine ⟨fun c1 c2 _ => (trickle_fixed_gate_collapses 257 (by omega) c1 c2).2, ?_⟩
  refine ⟨257, by omega, by omega, ?_⟩
  apply History.impossible (view := fun _ : Fin 257 => ()) (fun _ : Fin 257 => ()) (fun _ _ _ => rfl)
    (a := ⟨0, by omega⟩) (b := ⟨1, by omega⟩) rfl
  rw [trickle_close_exact 257 (by omega) 0 257 (by omega) (by omega) (by omega),
      trickle_close_exact 257 (by omega) 1 257 (by omega) (by omega) (by omega)]
  decide

/-! ### Part 3: Procedure vs Answer-Only Artifact Separation -/

/-- A task family where the active mechanism `m : Bool` determines which repair action
    succeeds (`repairOutcome m act = (act == m)`). -/
def repairOutcome (mech act : Bool) : Bool := act == mech

/-- Answer-only artifact impossibility (`History.impossible`): ANY fixed answer-only
    artifact (ignoring current world observations) necessarily fails on the flipped
    mechanism `!ans`, and no constant view can be `Sufficient` for the required action. -/
theorem answer_only_fails_flipped_mechanism (ans : Bool) :
    repairOutcome (!ans) ans = false ∧
    ∀ {K : Type} (post : Unit → K),
      ¬ Sufficient (fun _ : Bool => post ()) (fun m : Bool => m) := by
  refine ⟨by cases ans <;> rfl, ?_⟩
  intro K post
  exact History.impossible (view := fun _ : Bool => ()) (fun _ : Bool => post ()) (fun _ _ _ => rfl)
    (a := false) (b := true) rfl (by decide)

/-- Diagnostic procedure artifact soundness: if a permitted probe view `probeObs : Bool → Obs`
    separates mechanisms (`probeObs false ≠ probeObs true`), then there exists a diagnostic
    procedure factoring strictly through `probeObs` that achieves `100%` repair success
    across BOTH mechanisms AND satisfies `Discrimination.Adequate probeObs id`. -/
theorem procedure_artifact_succeeds_all_mechanisms {Obs : Type} [DecidableEq Obs]
    (probeObs : Bool → Obs) (hsep : probeObs false ≠ probeObs true) :
    let decideAction : Obs → Bool := fun o => if o = probeObs true then true else false
    (∀ m : Bool, repairOutcome m (decideAction (probeObs m)) = true) ∧
    Adequate probeObs (fun m : Bool => m) := by
  refine ⟨?_, ?_⟩
  · intro m
    cases m
    · simp [repairOutcome, ite_eq_right hsep]
    · simp [repairOutcome]
  · refine ⟨?_, ⟨false, true, by decide⟩⟩
    intro a b heq
    cases a <;> cases b
    · rfl
    · exact False.elim (hsep heq)
    · exact False.elim (hsep heq.symm)
    · rfl

/-- Converse necessity: ANY diagnostic procedure `decideAction ∘ view` that succeeds across
    both mechanisms MUST use a separating view (`Discrimination.Adequate view id`)! -/
theorem procedure_requires_separating_probe {Obs : Type}
    (view : Bool → Obs) (decideAction : Obs → Bool)
    (hsucceeds : ∀ m : Bool, repairOutcome m (decideAction (view m)) = true) :
    Adequate view (fun m : Bool => m) := by
  have hdec : ∀ m : Bool, decideAction (view m) = m := by
    intro m
    have h := hsucceeds m
    unfold repairOutcome at h
    exact beq_iff_eq.mp h
  refine ⟨?_, ⟨false, true, by decide⟩⟩
  intro a b heq
  rw [← hdec a, ← hdec b, heq]

/-- Concrete inhabited Mill witness separating diagnostic procedure vs answer-only
    artifacts on the shuttered-toggle mechanism (`m = false` = `lowHeadpond`,
    `m = true` = `restrictedInlet`):
    - The reversible toggle probe emits permitted trace `[100, 100]` vs `[100, 900]`
      (cost `15 ≤ 30`, length `1 ≤ 4`).
    - Diagnostic procedure succeeds on BOTH `false` and `true`.
    - Answer-only artifact (`false`) succeeds on `false` but FAILS on flipped `true`. -/
theorem mill_procedure_vs_answer_witness :
    let worldOf : Bool → MillState := fun m => if m then shutteredInlet else shutteredHeadpond
    let probeObs : Bool → List Nat := fun m => runObs millSys (worldOf m) [.toggleActuator]
    let procAction : List Nat → Bool := fun o => if o == [100, 900] then true else false
    let answerOnly : Bool := false
    PermittedTape millSys ActiveMillA 4 30 [.toggleActuator] ∧
    probeObs false ≠ probeObs true ∧
    (∀ m : Bool, repairOutcome m (procAction (probeObs m)) = true) ∧
    repairOutcome false answerOnly = true ∧
    repairOutcome true answerOnly = false := by
  refine ⟨⟨fun _ _ => trivial, by decide, by decide⟩, by decide, ?_, rfl, rfl⟩
  intro m; cases m <;> decide

end WrelaVerify.NecessaryDistinction
