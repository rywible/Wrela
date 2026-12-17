import WrelaVerify.MoralInvariants

/-!
# An exact optimization for private Gödel patch batches

This is a compiler-side certificate for the **atomic final-state** interface
`applyGodelPatches`, not a new switch or a learned policy. Each valid patch
writes just one constant field. Retaining only the last write of each target
is optimal in number of patch applications, even compared with *all* other
batches having the same final state on every input. It needs no cost oracle,
sampled endpoint hash, or enumeration of the powerset of deletions.

Only a private, unobserved staging buffer has this interface. Do not collapse
steps across reads, evidence, version checks or interrupts. The full source
remains the validation, audit and simulated-work ledger: this result creates
no energy, thought or action credits. No production route is enabled here.
-/

namespace WrelaVerify.GodelSearch
open WrelaVerify.MoralInvariants

local instance : LawfulBEq GodelTarget where
  rfl := by intro k; cases k <;> rfl
  eq_of_beq := by intro k l h; cases k <;> cases l <;> first | rfl | contradiction

/-- A strict subsequence is not required: an already compact batch is fixed. -/
def compact : List GodelPatch → List GodelPatch
  | [] => []
  | p :: ps =>
    let rest := compact ps
    if p.target ∈ rest.map GodelPatch.target then rest else p :: rest

private theorem shape (xs : List GodelPatch) :
    (compact xs).Sublist xs ∧ ((compact xs).map GodelPatch.target).Nodup ∧
    ∀ k, k ∈ (compact xs).map GodelPatch.target ↔ k ∈ xs.map GodelPatch.target := by
  induction xs with
  | nil => simp [compact]
  | cons p ps ih =>
    obtain ⟨sub, nodup, keys⟩ := ih
    simp only [compact]
    split
    · rename_i hit
      refine ⟨sub.cons _, nodup, fun k => ?_⟩
      rw [List.map_cons, List.mem_cons, keys]
      exact ⟨Or.inr, fun h => h.elim (fun eq => eq ▸ (keys _).mp hit) id⟩
    · rename_i miss
      refine ⟨sub.cons_cons _, List.nodup_cons.mpr ⟨miss, nodup⟩, fun k => ?_⟩
      simp only [List.map_cons, List.mem_cons, keys]

/-- Constitutional targets never pass validation and have no mutable slot. -/
private def readSlot (k : GodelTarget) (s : MoralAgentState) : Int :=
  match k with
  | .ssmDecayQ15 => s.ssmDecayQ15
  | .puctC => s.puctC
  | .sleepReplayRate => s.sleepReplayRate
  | .kbankDeltaKt => s.kbankDeltaKt
  | .moeRoutingTemp => s.moeRoutingTemp
  | .hyperNetSeed => s.hyperNetSeed
  | _ => 0

private theorem read_write (s : MoralAgentState) (p : GodelPatch)
    (ok : checkGodelPatch p = true) (k : GodelTarget) :
    readSlot k (applyGodelSwitch s p) =
      if k = p.target then p.newValue else readSlot k s := by
  have legal := (Bool.and_eq_true _ _).mp ok |>.1
  simp only [applyGodelSwitch, ok, ↓reduceIte]
  cases h : p.target <;> simp [h, isWhitelistedTarget] at legal
  all_goals cases k <;> simp [readSlot]

private theorem read_miss (xs : List GodelPatch) (k : GodelTarget)
    (miss : k ∉ xs.map GodelPatch.target) (s : MoralAgentState) :
    readSlot k (applyGodelPatches s xs) = readSlot k s := by
  induction xs generalizing s with
  | nil => rfl
  | cons p ps ih =>
    simp only [List.map_cons, List.mem_cons, not_or] at miss
    change readSlot k (applyGodelPatches (applyGodelSwitch s p) ps) = _
    rw [ih miss.2]
    by_cases ok : checkGodelPatch p = true
    · rw [read_write s p ok k, ite_eq_right miss.1]
    · simp [applyGodelSwitch, ok]

private theorem read_hit (xs : List GodelPatch) (ok : xs.all checkGodelPatch = true)
    (k : GodelTarget) (hit : k ∈ xs.map GodelPatch.target) (s t : MoralAgentState) :
    isWhitelistedTarget k = true ∧
    readSlot k (applyGodelPatches s xs) = readSlot k (applyGodelPatches t xs) := by
  induction xs generalizing s t with
  | nil => simp at hit
  | cons p ps ih =>
    simp only [List.all_cons, Bool.and_eq_true] at ok
    change _ ∧ readSlot k (applyGodelPatches (applyGodelSwitch s p) ps) =
      readSlot k (applyGodelPatches (applyGodelSwitch t p) ps)
    by_cases tail : k ∈ ps.map GodelPatch.target
    · exact ih ok.2 tail _ _
    simp only [List.map_cons, List.mem_cons, tail, or_false] at hit
    subst k
    refine ⟨(Bool.and_eq_true _ _).mp ok.1 |>.1, ?_⟩
    rw [read_miss ps _ tail, read_miss ps _ tail, read_write s p ok.1,
      read_write t p ok.1]
    simp

private theorem overwritten (p : GodelPatch) (ps : List GodelPatch)
    (hp : checkGodelPatch p = true) (ok : ps.all checkGodelPatch = true)
    (hit : p.target ∈ ps.map GodelPatch.target) (s : MoralAgentState) :
    applyGodelPatches (applyGodelSwitch s p) ps = applyGodelPatches s ps := by
  have eq (k : GodelTarget) :
      readSlot k (applyGodelPatches (applyGodelSwitch s p) ps) =
      readSlot k (applyGodelPatches s ps) := by
    by_cases mem : k ∈ ps.map GodelPatch.target
    · exact (read_hit ps ok k mem _ _).2
    rw [read_miss ps k mem, read_miss ps k mem, read_write s p hp, ite_eq_right]
    exact fun h => mem (h ▸ hit)
  have layer (xs : List GodelPatch) (a : MoralAgentState) :
      (applyGodelPatches a xs).layerA = a.layerA := by
    induction xs generalizing a with
    | nil => rfl
    | cons q qs ih =>
      change (applyGodelPatches (applyGodelSwitch a q) qs).layerA = _
      rw [ih]
      unfold applyGodelSwitch
      split
      · cases q.target <;> rfl
      · rfl
  have hl := (layer (p :: ps) s).trans (layer ps s).symm
  change (applyGodelPatches (applyGodelSwitch s p) ps).layerA = _ at hl
  exact (MoralAgentState.mk.injEq ..).mpr
    ⟨hl, eq .ssmDecayQ15, eq .puctC, eq .sleepReplayRate, eq .kbankDeltaKt,
      eq .moeRoutingTemp, eq .hyperNetSeed⟩

theorem compact_exact (xs : List GodelPatch) (ok : xs.all checkGodelPatch = true)
    (s : MoralAgentState) :
    applyGodelPatches s (compact xs) = applyGodelPatches s xs := by
  induction xs generalizing s with
  | nil => rfl
  | cons p ps ih =>
    simp only [List.all_cons, Bool.and_eq_true] at ok
    simp only [compact]
    split
    · rename_i hit
      exact (ih ok.2 s).trans
        (overwritten p ps ok.1 ok.2 (((shape ps).2.2 _).mp hit) s).symm
    · exact ih ok.2 (applyGodelSwitch s p)

/-- Every retained target is necessary: a batch missing it leaves two
    distinct initial values distinct, whereas the source overwrites both. -/
theorem compact_minimum (xs ys : List GodelPatch) (ok : xs.all checkGodelPatch = true)
    (same : ∀ s, applyGodelPatches s ys = applyGodelPatches s xs) :
    (compact xs).length ≤ ys.length := by
  obtain ⟨_, nodup, keys⟩ := shape xs
  suffices sub : (compact xs).map GodelPatch.target ⊆ ys.map GodelPatch.target by
    simpa using nodup.length_le_of_subset sub
  intro k hit
  apply Classical.byContradiction
  intro miss
  let a : MoralAgentState := ⟨witnessLayerA, 1, 1, 1, 1, 1, 1⟩
  let b : MoralAgentState := ⟨witnessLayerA, 2, 2, 2, 2, 2, 2⟩
  obtain ⟨legal, eq⟩ := read_hit xs ok k ((keys k).mp hit) a b
  rw [← same a, ← same b, read_miss ys k miss, read_miss ys k miss] at eq
  cases k <;> simp [isWhitelistedTarget, readSlot, a, b] at legal eq


/-- Private staging cost model in abstract operations, not wall time or
    simulated work. Charge one decision, one check and one staging operation
    per input patch, and a full n-by-n allowance for target probes (each
    compact tail is a sublist of the source). No caller-supplied cost. -/
def planningCharge (xs : List GodelPatch) : Nat :=
  1 + xs.length * (2 + xs.length)

/-- Only propose a replacement if the whole source passes the existing
    checker and repeated use at this horizon repays planning strictly.
    On rejection retain the incumbent; planning already spent is sunk.
    A forecast of reuse does not prove that those uses will occur. -/
def stage (uses : Nat) (xs : List GodelPatch) : Option (List GodelPatch) :=
  if xs.all checkGodelPatch then
    let out := compact xs
    if planningCharge xs + uses * out.length < uses * xs.length then some out else none
  else none

theorem stage_sound (uses : Nat) (xs ys : List GodelPatch) (h : stage uses xs = some ys) :
    xs.all checkGodelPatch = true ∧ ys.Sublist xs ∧ ys.all checkGodelPatch = true ∧
    planningCharge xs + uses * ys.length < uses * xs.length ∧
    (∀ s, applyGodelPatches s ys = applyGodelPatches s xs) ∧
    ∀ s, ConstitutionalInvariant s →
      (applyGodelPatches s ys).layerA = s.layerA ∧
      ConstitutionalInvariant (applyGodelPatches s ys) := by
  simp only [stage] at h
  split at h <;> try contradiction
  rename_i ok
  split at h <;> try contradiction
  rename_i cheaper
  cases h
  have sub := (shape xs).1
  exact ⟨ok, sub, List.all_eq_true.mpr (fun _ mem =>
    List.all_eq_true.mp ok _ (sub.subset mem)), cheaper, compact_exact xs ok,
    fun s inv => godelSwitch_whitelist_closure s _ inv⟩

/-- With the same planning charge, no strictly profitable equivalent
    batch escapes the selector. This compares only batch applications,
    not alternative algorithms for planning or host execution. -/
theorem stage_complete (uses : Nat) (xs ys : List GodelPatch)
    (ok : xs.all checkGodelPatch = true)
    (same : ∀ s, applyGodelPatches s ys = applyGodelPatches s xs)
    (gain : planningCharge xs + uses * ys.length < uses * xs.length) :
    stage uses xs = some (compact xs) := by
  have best := Nat.mul_le_mul_left uses (compact_minimum xs ys ok same)
  have drop := Nat.lt_of_le_of_lt (Nat.add_le_add_left best (planningCharge xs)) gain
  simp [stage, ok, drop]

/-- Exercise an intervening distinct target, exact break-even and rejection of
    an invalid write even when a valid later write would mask it. -/
theorem stage_examples :
    let a : GodelPatch := ⟨.ssmDecayQ15, 30000⟩
    let b : GodelPatch := ⟨.puctC, 32⟩
    let xs := [a, b, witnessValidPatch]
    stage 17 xs = some [b, witnessValidPatch] ∧ stage 16 xs = none ∧
    stage 100 [witnessBadSsmOverflowPatch, b, witnessValidPatch] = none ∧
    stage 100 [witnessBadLayerAPatch, a, witnessValidPatch] = none ∧
    stage 100 [a, b] = none ∧ stage 0 xs = none := by decide

/-- Only observational ranking, never a switch. Rejected bytes cannot
    acquire the right to replace the incumbent by being shorter. -/
inductive ByteShadow (Rejection Evidence : Type) where
  | retainNoGain
  | retainRejected (reason : Rejection)
  | smaller (evidence : Evidence)

def ByteShadow.selected {R E : Type} (incumbent alternative : ByteArray) :
    ByteShadow R E → ByteArray
  | .smaller _ => alternative
  | _ => incumbent

/-- Compare the two emitted artifacts, not scores passed by a caller.
    A tie favors the incumbent. Only a strictly smaller artifact needs
    the bounded audit/replay trial. -/
def selectBytes {R E : Type} (incumbent alternative : ByteArray)
    (trial : Unit → Except R E) : ByteShadow R E :=
  if alternative.size < incumbent.size then
    match trial () with
    | .error reason => .retainRejected reason
    | .ok evidence => .smaller evidence
  else .retainNoGain

/-- The result has minimum encoded bytes among the incumbent and the
    alternative admitted by this exact trial. Rejection or a tie retains
    the incumbent bytes. This is not a theorem about the trial's scope,
    another emitter, elapsed work, or authorization to deploy. -/
theorem selectBytes_contract {R E : Type} (incumbent alternative : ByteArray)
    (trial : Unit → Except R E) :
    let decision := selectBytes incumbent alternative trial
    let result := decision.selected incumbent alternative
    result.size ≤ incumbent.size ∧
    (∀ evidence, trial () = .ok evidence → result.size ≤ alternative.size) ∧
    (∀ evidence, decision = .smaller evidence ↔
      trial () = .ok evidence ∧ alternative.size < incumbent.size) ∧
    (incumbent.size ≤ alternative.size → result = incumbent) ∧
    (∀ reason, trial () = .error reason → result = incumbent) := by
  dsimp only
  by_cases improvement : alternative.size < incumbent.size
  · cases tried : trial () with
    | error reason => simp [selectBytes, improvement, tried, ByteShadow.selected]
    | ok evidence =>
      simp [selectBytes, improvement, tried, ByteShadow.selected,
        Nat.le_of_lt improvement, Nat.not_le_of_lt improvement]
  · have retain : incumbent.size ≤ alternative.size := Nat.le_of_not_lt improvement
    simp [selectBytes, improvement, ByteShadow.selected, retain]

-- Zero gain must not offer an alternative; a smaller rejected binary
-- must not be returned in place of the actual incumbent bytes.
#guard
  let incumbent : ByteArray := ⟨#[3, 7]⟩
  let tied : ByteArray := ⟨#[8, 9]⟩
  let short : ByteArray := ⟨#[1]⟩
  let accept (_ : Unit) : Except String Unit := .ok ()
  let reject (_ : Unit) : Except String Unit := .error "different scratch"
  match selectBytes incumbent tied accept, selectBytes incumbent short reject,
    selectBytes incumbent short accept with
  | .retainNoGain, .retainRejected reason, winner@(.smaller ()) =>
    reason == "different scratch" && winner.selected incumbent short == short
  | _, _, _ => false

end WrelaVerify.GodelSearch
