/- S9–S10 & W5: Complete 14-constructor `ParStmt` read/effect summaries,
   relative-patch incremental cone reuse with ordered alias & absent-key
   stability, incremental vs eager parity with earliest-stop preservation,
   S10 closed-form temporal operators (modular affine & bounded reservoir),
   and W5 eager delay-line vs ticketed delivery-queue equivalence. -/
import WrelaIR.ParIR
import WrelaVerify.History
import WrelaVerify.HistoryRun

namespace WrelaVerify.ReadEffectCone
open WrelaCore WrelaLang WrelaIR WrelaVerify.History

/-! ### Part 1 (S9): Complete 14-constructor `ParStmt` read & effect extraction -/

/-- Checked structural dependency summary for lowered `ParIR` statements.
    Captures read/write column sets, ordered-alias sensitivity, opaque barriers,
    clock-phase sensitivity, and absent-key / cold-slab lookup dependence. -/
structure EffectSummary where
  reads : List ColRef
  writes : List ColRef
  orderedAlias : Bool
  opaqueBarrier : Bool
  clockSensitive : Bool
  negativeKeyAware : Bool
  deriving Repr, DecidableEq

def EffectSummary.empty : EffectSummary :=
  ⟨[], [], false, false, false, false⟩

def EffectSummary.seq (a b : EffectSummary) : EffectSummary :=
  ⟨a.reads ++ b.reads,
   a.writes ++ b.writes,
   a.orderedAlias || b.orderedAlias,
   a.opaqueBarrier || b.opaqueBarrier,
   a.clockSensitive || b.clockSensitive,
   a.negativeKeyAware || b.negativeKeyAware⟩

/-- Extract conservative read/effect dependencies for every constructor of
    `WrelaIR.ParStmt` (all 14 constructors covered exhaustively). -/
def stmtEffects : ParStmt → EffectSummary
  | .parMap _ _ inputs outputs _ =>
    ⟨inputs, outputs, false, false, false, false⟩
  | .parShear _ _ target _ _ =>
    ⟨[target], [target], true, false, false, false⟩
  | .parEdgeFlux _ field _ =>
    ⟨[field], [field], true, false, false, false⟩
  | .parStencil _ _ src dst _ _ =>
    ⟨[src], [dst], false, false, false, true⟩
  | .parReduce _ _ _ _ _ =>
    ⟨[], [], true, false, false, false⟩
  | .parScan _ _ _ _ dst =>
    ⟨[dst], [dst], true, false, false, false⟩
  | .parScatter _ _ dst _ _ =>
    ⟨[dst], [dst], true, false, false, false⟩
  | .parTopK _ _ scores winners =>
    ⟨[scores], [winners], true, false, false, false⟩
  | .parLinearOp _ _ src dst =>
    ⟨[src], [dst], false, false, false, false⟩
  | .coldSlabRead _ _ _ dst =>
    ⟨[], [dst], false, false, false, true⟩
  | .parSpeculate fast _ exact _ =>
    let ef := EffectSummary.seq (stmtEffects fast) (stmtEffects exact)
    { ef with orderedAlias := true }
  | .snapshot srcCols scratchCols =>
    ⟨srcCols, scratchCols, false, false, false, false⟩
  | .clockGate _ body =>
    let eb := body.foldl (fun acc s => EffectSummary.seq acc (stmtEffects s)) EffectSummary.empty
    { eb with clockSensitive := true }
  | .seqKernel _ =>
    ⟨[], [], true, true, true, true⟩

def progEffects (stmts : List ParStmt) : EffectSummary :=
  stmts.foldl (fun acc s => EffectSummary.seq acc (stmtEffects s)) EffectSummary.empty

theorem progEffects_append (a b : List ParStmt) :
    progEffects (a ++ b) = EffectSummary.seq (progEffects a) (progEffects b) := by
  have aux (init : EffectSummary) (xs : List ParStmt) :
      xs.foldl (fun acc s => EffectSummary.seq acc (stmtEffects s)) init =
        EffectSummary.seq init (progEffects xs) := by
    induction xs generalizing init with
    | nil =>
      cases init
      simp [progEffects, EffectSummary.seq, EffectSummary.empty]
    | cons x xs ih =>
      simp only [progEffects, List.foldl_cons] at *
      rw [ih (EffectSummary.seq init (stmtEffects x)), ih (EffectSummary.seq EffectSummary.empty (stmtEffects x))]
      cases init; cases stmtEffects x; cases progEffects xs
      simp [EffectSummary.seq, EffectSummary.empty, List.append_assoc, Bool.or_assoc]
  unfold progEffects
  rw [List.foldl_append]
  exact aux _ b

/-- Concrete inhabited witness for every single one of the 14 `ParStmt` constructors. -/
def dummyKernel : PureKernel := .constInt 0
def dummyCol : ColRef := ⟨"field.x", .i32, "I", 1, .world⟩
def dummyCol2 : ColRef := ⟨"field.y", .i32, "I", 1, .world⟩
def dummySpace : SpaceKind := .fin 1
def dummyTopo : Topology := ⟨"E", .fin 1, 1, .clamp⟩

def witnessForTag (tag : Fin 14) : ParStmt :=
  match tag.val with
  | 0  => .parMap dummySpace none [dummyCol] [dummyCol2] dummyKernel
  | 1  => .parShear dummySpace none dummyCol .addEq dummyKernel
  | 2  => .parEdgeFlux dummyTopo dummyCol dummyKernel
  | 3  => .parStencil dummyTopo 1 dummyCol dummyCol2 ⟨2, 1, 2, .i32⟩ none
  | 4  => .parReduce dummySpace .add (.intV 0) dummyKernel ⟨"s", .i32⟩
  | 5  => .parScan dummySpace .add (.intV 0) dummyKernel dummyCol
  | 6  => .parScatter dummySpace .add dummyCol dummyKernel dummyKernel
  | 7  => .parTopK dummySpace 1 dummyCol dummyCol2
  | 8  => .parLinearOp .fwht ⟨"t", 16⟩ dummyCol dummyCol2
  | 9  => .coldSlabRead ⟨"c", "b", 64, 64⟩ dummyKernel 1 dummyCol2
  | 10 => .parSpeculate (.snapshot [dummyCol] [dummyCol2]) dummyKernel
            (.parShear dummySpace none dummyCol .addEq dummyKernel) 0
  | 11 => .snapshot [dummyCol] [dummyCol2]
  | 12 => .clockGate .always [.parMap dummySpace none [dummyCol] [dummyCol2] dummyKernel]
  | _  => .seqKernel ⟨"opaque", 0, []⟩

/-- Exhaustive constructor coverage theorem: every `ParStmt` constructor `0..13`
    is inhabited with exact `ctorTag`, and critical semantic flags (`orderedAlias`,
    `opaqueBarrier`, `clockSensitive`, `negativeKeyAware`) hold on their
    corresponding constructors. -/
theorem stmtEffects_covers_all_14_ctors :
    (∀ tag : Fin 14, (witnessForTag tag).ctorTag = tag) ∧
    (stmtEffects (witnessForTag ⟨1, by decide⟩)).orderedAlias = true ∧
    (stmtEffects (witnessForTag ⟨2, by decide⟩)).orderedAlias = true ∧
    (stmtEffects (witnessForTag ⟨3, by decide⟩)).negativeKeyAware = true ∧
    (stmtEffects (witnessForTag ⟨9, by decide⟩)).negativeKeyAware = true ∧
    (stmtEffects (witnessForTag ⟨12, by decide⟩)).clockSensitive = true ∧
    (stmtEffects (witnessForTag ⟨13, by decide⟩)).opaqueBarrier = true := by
  refine ⟨?_, by simp [witnessForTag, stmtEffects], by simp [witnessForTag, stmtEffects],
    by simp [witnessForTag, stmtEffects], by simp [witnessForTag, stmtEffects],
    by simp [witnessForTag, stmtEffects], by simp [witnessForTag, stmtEffects]⟩
  rintro ⟨v, hv⟩
  match v, hv with
  | 0, _ | 1, _ | 2, _ | 3, _ | 4, _ | 5, _ | 6, _
  | 7, _ | 8, _ | 9, _ | 10, _ | 11, _ | 12, _ | 13, _ => rfl

/-! ### Part 2 (S9): Relative-patch incremental cone reuse, ordered aliases & absent keys -/

/-- Key-value store with explicit `Option V` so absent keys (`none`) are
    first-class and distinguished from present zeros (`some 0`). -/
abbrev Store (K V : Type) := K → Option V

/-- Ordered relative write patch: writes are applied sequentially onto the
    CURRENT base store, preserving visit order on aliased keys and leaving
    all unwritten keys untouched. -/
def applyPatch {K V : Type} [DecidableEq K] (base : Store K V) :
    List (K × Option V) → Store K V
  | [] => base
  | (k, v) :: rest =>
    applyPatch (fun q => if q = k then v else base q) rest

theorem applyPatch_complement {K V : Type} [DecidableEq K]
    (base : Store K V) (patch : List (K × Option V)) (q : K)
    (notWritten : ∀ kv ∈ patch, kv.1 ≠ q) :
    applyPatch base patch q = base q := by
  induction patch generalizing base with
  | nil => rfl
  | cons kv rest ih =>
    rcases kv with ⟨k, v⟩
    have hneq : k ≠ q := notWritten (k, v) (List.mem_cons_self ..)
    have hrest : ∀ p ∈ rest, p.1 ≠ q :=
      fun p hp => notWritten p (List.mem_cons_of_mem _ hp)
    rw [applyPatch, ih _ hrest]
    simp [Ne.symm hneq]

/-- A deterministic kernel annotated with its static read cone `reads`,
    write footprint `writes`, and relative ordered write-patch generator `run`. -/
structure ConeKernel (K V : Type) where
  reads : List K
  writes : List K
  run : Store K V → List (K × Option V)

/-- S9 sufficiency obligation: equal read-cone projections (including absent
    `none` slots!) imply identical relative write patches, and every emitted
    write stays within the declared `writes` footprint. -/
structure ConeSound {K V : Type} (ker : ConeKernel K V) : Prop where
  sufficient : Sufficient (fun s : Store K V => ker.reads.map s) ker.run
  bounded : ∀ s kv, kv ∈ ker.run s → kv.1 ∈ ker.writes

def ConeKernel.step {K V : Type} [DecidableEq K] (ker : ConeKernel K V) (s : Store K V) :
    Store K V :=
  applyPatch s (ker.run s)

/-- Lift any `ConeSound` kernel directly into `WrelaVerify.History.Patch`,
    proving that replaying a cached relative write patch onto a DIFFERENT
    current store `cur` agrees bit-for-bit with fresh execution on every key
    and leaves the complement outside `ker.writes` untouched! -/
def conePatch {K V : Type} [DecidableEq K] (ker : ConeKernel K V) (ok : ConeSound ker) :
    Patch (fun s : Store K V => ker.reads.map s) ker.step
      (fun s : Store K V => fun q => if q ∈ ker.writes then none else s q)
      (List (K × Option V)) where
  extract := ker.run
  apply := applyPatch
  enough := ok.sufficient
  correct := fun _ => rfl
  frame := by
    intro s
    funext q
    by_cases hq : q ∈ ker.writes
    · simp [hq]
    · simp only [hq, ↓reduceIte, ConeKernel.step]
      exact applyPatch_complement s (ker.run s) q (fun kv hmem heq =>
        hq (heq ▸ ok.bounded s kv hmem))

/-- Exact cached replay theorem for relative patches (S9):
    whenever `old` and `cur` agree on `ker.reads` (including absent keys!),
    applying `ker.run old` to `cur` equals `ker.step cur`, even when `old ≠ cur`
    everywhere outside `ker.reads`. -/
theorem cone_patch_exact {K V : Type} [DecidableEq K]
    (ker : ConeKernel K V) (ok : ConeSound ker)
    (old cur : Store K V) (same : ker.reads.map old = ker.reads.map cur) :
    applyPatch cur (ker.run old) = ker.step cur := by
  have h := ok.sufficient old cur same
  simp only [ConeKernel.step, h]

/-- Ordered alias theorem (S9): reversing an aliased relative write patch
    changes the final value, proving write order must be preserved in S9
    summaries (a set of writes is insufficient). -/
theorem ordered_alias_order_matters :
    let base : Store Nat Int := fun _ => none
    let fwd : List (Nat × Option Int) := [(0, some 1), (0, some 2)]
    let rev : List (Nat × Option Int) := [(0, some 2), (0, some 1)]
    applyPatch base fwd 0 = some 2 ∧
    applyPatch base rev 0 = some 1 ∧
    applyPatch base fwd 0 ≠ applyPatch base rev 0 := by
  decide

/-- Absent-key stability & insertion invalidation theorem (S9):
    1. If key `k` is absent (`none`) in both `old` and `cur`, the read key agrees.
    2. Inserting a previously-absent key (`none -> some 0`) strictly changes
       the read-cone key, forcing cache invalidation. -/
theorem absent_key_invalidation {K : Type} [DecidableEq K] (k : K)
    (old : Store K Int) (habs : old k = none) :
    let inserted : Store K Int := fun q => if q = k then some 0 else old q
    [k].map old = [none] ∧
    [k].map inserted = [some 0] ∧
    [k].map old ≠ [k].map inserted := by
  simp [habs]

/-! ### Part 3 (S9): Incremental dirty-cone execution vs eager evaluation & FirstStop -/

/-- A cached kernel paired with its last-computed read snapshot and patch. -/
structure CachedKernel (K V : Type) where
  ker : ConeKernel K V
  lastReads : List (Option V)
  lastPatch : List (K × Option V)

def CacheValid {K V : Type} (ck : CachedKernel K V) : Prop :=
  ∃ orig : Store K V, ck.lastReads = ck.ker.reads.map orig ∧ ck.lastPatch = ck.ker.run orig

/-- Incremental cone step for one kernel: reuse `lastPatch` on the CURRENT
    store `cur` when `reads` are unchanged (skipping `ker.run`), otherwise
    recompute `ker.run cur` and refresh the cache entry. -/
def incrementalOne {K V : Type} [DecidableEq K] [DecidableEq V]
    (ck : CachedKernel K V) (cur : Store K V) : Store K V × CachedKernel K V :=
  let nowReads := ck.ker.reads.map cur
  if nowReads == ck.lastReads then
    (applyPatch cur ck.lastPatch, ck)
  else
    let p := ck.ker.run cur
    (applyPatch cur p, ⟨ck.ker, nowReads, p⟩)

theorem incrementalOne_exact {K V : Type} [DecidableEq K] [DecidableEq V]
    (ck : CachedKernel K V) (ok : ConeSound ck.ker) (valid : CacheValid ck)
    (cur : Store K V) :
    let res := incrementalOne ck cur
    res.1 = ck.ker.step cur ∧ CacheValid res.2 := by
  unfold incrementalOne
  dsimp only
  split
  · rename_i hhit
    have heq : ck.ker.reads.map cur = ck.lastReads := beq_iff_eq.mp hhit
    obtain ⟨orig, hreads, hpatch⟩ := valid
    have hsame : ck.ker.reads.map orig = ck.ker.reads.map cur := hreads.symm.trans heq.symm
    refine ⟨?_, ⟨orig, hreads, hpatch⟩⟩
    rw [hpatch]
    exact cone_patch_exact ck.ker ok orig cur hsame
  · exact ⟨rfl, ⟨cur, rfl, rfl⟩⟩

/-- Eager sequential execution of a pipeline of kernels. -/
def eagerPipeline {K V : Type} [DecidableEq K]
    (ks : List (ConeKernel K V)) (s : Store K V) : Store K V :=
  ks.foldl (fun st k => k.step st) s

/-- Incremental execution of a cached pipeline of kernels. -/
def incrementalPipeline {K V : Type} [DecidableEq K] [DecidableEq V] :
    List (CachedKernel K V) → Store K V → Store K V × List (CachedKernel K V)
  | [], s => (s, [])
  | ck :: rest, s =>
    let (s1, ck1) := incrementalOne ck s
    let (s2, rest1) := incrementalPipeline rest s1
    (s2, ck1 :: rest1)

/-- Main S9 Incremental vs Eager Parity Theorem:
    Across ANY ordered pipeline of `ConeSound` kernels with valid initial cache,
    incremental cone reuse produces the EXACT same store on every key as eager
    evaluation AND preserves cache validity for all subsequent ticks. -/
theorem incremental_pipeline_parity {K V : Type} [DecidableEq K] [DecidableEq V]
    (cks : List (CachedKernel K V))
    (hsound : ∀ ck ∈ cks, ConeSound ck.ker)
    (hvalid : ∀ ck ∈ cks, CacheValid ck)
    (s : Store K V) :
    let res := incrementalPipeline cks s
    res.1 = eagerPipeline (cks.map CachedKernel.ker) s ∧
    (∀ ck ∈ res.2, CacheValid ck) := by
  induction cks generalizing s with
  | nil =>
    exact ⟨rfl, fun _ h => nomatch h⟩
  | cons ck rest ih =>
    have hckSound : ConeSound ck.ker := hsound ck (List.mem_cons_self ..)
    have hckValid : CacheValid ck := hvalid ck (List.mem_cons_self ..)
    have hrestSound : ∀ c ∈ rest, ConeSound c.ker :=
      fun c hc => hsound c (List.mem_cons_of_mem _ hc)
    have hrestValid : ∀ c ∈ rest, CacheValid c :=
      fun c hc => hvalid c (List.mem_cons_of_mem _ hc)
    obtain ⟨hs1, hck1Valid⟩ := incrementalOne_exact ck hckSound hckValid s
    simp only [incrementalPipeline, eagerPipeline, List.map_cons, List.foldl_cons]
    obtain ⟨hrestEq, hrestOutValid⟩ := ih hrestSound hrestValid (incrementalOne ck s).1
    refine ⟨?_, ?_⟩
    · rw [← hs1]
      exact hrestEq
    · intro c hc
      rcases List.mem_cons.mp hc with rfl | hmem
      · exact hck1Valid
      · exact hrestOutValid c hmem

/-- S9 Earliest-Stop Preservation across `History.advance` & `FirstStop`:
    A single-tick incremental cached step driven by an external input injection
    `inject` produces the EXACT same `History.advance` cursor, committed prefix,
    and earliest mandatory stop as eager evaluation for ANY `History.Policy`. -/
theorem incremental_history_firstStop {K V I D F R : Type}
    [DecidableEq K] [DecidableEq V]
    (inject : Store K V → I → Store K V)
    (cks : List (CachedKernel K V))
    (hsound : ∀ ck ∈ cks, ConeSound ck.ker)
    (hvalid : ∀ ck ∈ cks, CacheValid ck)
    (pol : Policy (Store K V) D F R)
    (cur : Cursor (Store K V) D F R)
    (inputs : List I) :
    let incStep : Store K V → I → Store K V :=
      fun st inp => (incrementalPipeline cks (inject st inp)).1
    let eagerStep : Store K V → I → Store K V :=
      fun st inp => eagerPipeline (cks.map CachedKernel.ker) (inject st inp)
    History.advance pol incStep cur inputs = History.advance pol eagerStep cur inputs := by
  dsimp only
  have hstepEq : (fun st inp => (incrementalPipeline cks (inject st inp)).1) =
      (fun st inp => eagerPipeline (cks.map CachedKernel.ker) (inject st inp)) := by
    funext st inp
    exact (incremental_pipeline_parity cks hsound hvalid (inject st inp)).1
  rw [hstepEq]

/-- S9 Negative Control (`History.impossible`): omitting a live read dependency
    (`key 1`) from the declared read cone `[0]` breaks sufficiency for a kernel
    that reads both keys `0` and `1`. -/
theorem stale_cone_impossible :
    let run : Store Nat Int → List (Nat × Option Int) := fun s =>
      [(2, some ((s 0).getD 0 + (s 1).getD 0))]
    ¬ Sufficient (fun s : Store Nat Int => ([0] : List Nat).map s) run := by
  let sA : Store Nat Int := fun k => if k = 0 then some 5 else if k = 1 then some 1 else none
  let sB : Store Nat Int := fun k => if k = 0 then some 5 else if k = 1 then some 9 else none
  apply History.impossible
    (view := fun s : Store Nat Int => ([0] : List Nat).map s)
    (key := fun s : Store Nat Int => ([0] : List Nat).map s)
    (fun _ _ eq => eq)
    (a := sA) (b := sB)
  · simp [sA, sB]
  · intro h
    simp [sA, sB] at h

/-! ### Part 4 (S10): Closed-form exact temporal operators -/

/-- Modular 32-bit affine operator `x ↦ a * x + b` over `BitVec 32`. -/
structure Affine32 where
  a : BitVec 32
  b : BitVec 32
  deriving Repr, DecidableEq

def Affine32.eval (f : Affine32) (x : BitVec 32) : BitVec 32 :=
  f.a * x + f.b

def Affine32.id : Affine32 := ⟨1, 0⟩

/-- Apply `f` first, then `g`: `(g ∘ f)(x) = g.a * (f.a * x + f.b) + g.b`. -/
def Affine32.comp (g f : Affine32) : Affine32 :=
  ⟨g.a * f.a, g.a * f.b + g.b⟩

theorem affine_compose_exact (g f : Affine32) (x : BitVec 32) :
    (g.comp f).eval x = g.eval (f.eval x) := by
  simp only [Affine32.comp, Affine32.eval, BitVec.mul_add, BitVec.mul_assoc, BitVec.add_assoc]

/-- Logarithmic-depth `n`-fold power by binary squaring (zero division by `a - 1`). -/
def Affine32.pow (f : Affine32) : Nat → Affine32
  | 0 => .id
  | n + 1 =>
    if (n + 1) % 2 = 0 then
      let half := f.pow ((n + 1) / 2)
      half.comp half
    else
      f.comp (f.pow n)

def iterAffine (f : Affine32) : Nat → BitVec 32 → BitVec 32
  | 0, x => x
  | n + 1, x => iterAffine f n (f.eval x)

private theorem iterAffine_add (f : Affine32) (m n : Nat) (x : BitVec 32) :
    iterAffine f (m + n) x = iterAffine f n (iterAffine f m x) := by
  induction m generalizing x with
  | zero => simp [iterAffine]
  | succ m ih =>
    rw [Nat.succ_add, iterAffine, iterAffine, ih]

private theorem iterAffine_succ_right (f : Affine32) (n : Nat) (x : BitVec 32) :
    iterAffine f (n + 1) x = f.eval (iterAffine f n x) := by
  rw [iterAffine_add, iterAffine, iterAffine]

/-- S10 modular affine jump soundness: `f.pow n` evaluates identically to
    `n` sequential applications of `f` for every `n : Nat` and `x : BitVec 32`. -/
theorem affinePow_exact (f : Affine32) (n : Nat) (x : BitVec 32) :
    (f.pow n).eval x = iterAffine f n x := by
  cases n with
  | zero =>
    simp [Affine32.pow, Affine32.id, Affine32.eval, iterAffine]
  | succ m =>
    rw [Affine32.pow]
    split
    · rename_i heven
      have _hlt : (m + 1) / 2 < m + 1 := Nat.div_lt_self (Nat.succ_pos m) (by decide)
      have hdouble : (m + 1) / 2 + (m + 1) / 2 = m + 1 := by omega
      rw [affine_compose_exact, affinePow_exact f ((m + 1) / 2),
          affinePow_exact f ((m + 1) / 2), ← iterAffine_add, hdouble]
    · rw [affine_compose_exact, affinePow_exact f m, ← iterAffine_succ_right]
termination_by n

/-- S10 bounded reservoir update `x ↦ min C (x + q)` iterated `n` times. -/
def reservoirStep (C q x : Nat) : Nat := min C (x + q)

def iterReservoir (C q : Nat) : Nat → Nat → Nat
  | 0, x => x
  | n + 1, x => iterReservoir C q n (reservoirStep C q x)

/-- Exact closed-form endpoint for bounded reservoir: `min C (x + n * q)`. -/
theorem reservoir_jump_exact (C q x n : Nat) (hbound : x ≤ C) :
    iterReservoir C q n x = min C (x + n * q) := by
  induction n generalizing x with
  | zero =>
    simp [iterReservoir]
    omega
  | succ n ih =>
    rw [iterReservoir, reservoirStep, ih (min C (x + q)) (Nat.min_le_left ..)]
    have hmul : (n + 1) * q = q + n * q := by
      rw [Nat.succ_mul, Nat.add_comm]
    rw [hmul]
    omega

/-- Exact earliest threshold hitting time for a bounded reservoir (S10):
    when `x < b ≤ C` and `q > 0`, `hit = (b - x + q - 1) / q` is the UNIQUE
    earliest tick reaching `≥ b`: every tick `t < hit` stays strictly `< b`,
    and tick `hit` reaches `≥ b`. -/
theorem reservoir_first_hit (C q x b : Nat) (hx : x < b) (hb : b ≤ C) (hq : 0 < q) :
    let hit := (b - x + q - 1) / q
    (∀ t < hit, iterReservoir C q t x < b) ∧
    b ≤ iterReservoir C q hit x := by
  dsimp only
  have hle : x ≤ C := Nat.le_of_lt (Nat.lt_of_lt_of_le hx hb)
  refine ⟨?_, ?_⟩
  · intro t ht
    rw [reservoir_jump_exact C q x t hle]
    have h1 : t + 1 ≤ (b - x + q - 1) / q := ht
    have h2 : (t + 1) * q ≤ b - x + q - 1 := by
      have := Nat.mul_le_mul_right q h1
      have hdiv := Nat.div_mul_le_self (b - x + q - 1) q
      omega
    have hmul : (t + 1) * q = t * q + q := by rw [Nat.succ_mul]
    omega
  · rw [reservoir_jump_exact C q x _ hle]
    have hdiv : b - x ≤ ((b - x + q - 1) / q) * q := by
      have hmod := Nat.div_add_mod (b - x + q - 1) q
      have hrem := Nat.mod_lt (b - x + q - 1) hq
      rw [Nat.mul_comm] at hmod
      omega
    omega

/-! ### Part 5 (W5): Eager delay line vs ticketed delivery queue equivalence -/

/-- Eager `d`-tick FIFO shift-register delay line (`slots.length = d`).
    Each tick pops the head (delivering it) and appends the new arrival at the tail. -/
def stepDelayLine {α : Type} (slots : List (Option α)) (arrival : Option α) :
    Option α × List (Option α) :=
  match slots with
  | [] => (arrival, [])
  | head :: tail => (head, tail ++ [arrival])

def runDelayLine {α : Type} (slots : List (Option α)) : List (Option α) → List (Option α)
  | [] => []
  | inp :: rest =>
    let (out, next) := stepDelayLine slots inp
    out :: runDelayLine next rest

/-- Ticketed delivery queue: stores only non-empty in-flight `(deliverTick, payload)`
    tickets — zero shifting on idle ticks! -/
abbrev TicketQueue (α : Type) := List (Nat × α)

def stepTicketQueue {α : Type} (d t : Nat) (q : TicketQueue α) (arrival : Option α) :
    Option α × TicketQueue α :=
  let q1 := match arrival with
    | none => q
    | some v => q ++ [(t + d, v)]
  let delivered := (q1.find? (fun e => e.1 == t)).map Prod.snd
  let q2 := q1.filter (fun e => e.1 != t)
  (delivered, q2)

def runTicketQueue {α : Type} (d t : Nat) (q : TicketQueue α) : List (Option α) → List (Option α)
  | [] => []
  | inp :: rest =>
    let (out, next) := stepTicketQueue d t q inp
    out :: runTicketQueue d (t + 1) next rest

/-- Canonical invariant tying a length-`d` eager delay line at tick `t` to a
    ticketed queue: for every offset `k < slots.length`, slot `k` matches the
    first ticket scheduled for tick `t + k`, and all tickets have timestamp `≥ t`
    and distinct timestamps strictly below `t + slots.length`. -/
private def QueueMatches {α : Type} (t : Nat) (slots : List (Option α)) (q : TicketQueue α) : Prop :=
  (∀ k (hk : k < slots.length), (q.find? (fun e => e.1 == t + k)).map Prod.snd = slots[k]) ∧
  (∀ e ∈ q, t ≤ e.1 ∧ e.1 < t + slots.length)

private theorem find?_append_none {α : Type} (p : α → Bool) (xs ys : List α)
    (hnone : xs.find? p = none) :
    (xs ++ ys).find? p = ys.find? p := by
  induction xs with
  | nil => rfl
  | cons x xs ih =>
    simp only [List.find?_cons] at hnone
    cases hp : p x with
    | true => simp [hp] at hnone
    | false =>
      simp only [hp] at hnone
      simp only [List.cons_append, List.find?_cons, hp]
      exact ih hnone

private theorem find?_append_left {α : Type} (p : α → Bool) (xs ys : List α)
    (h : ∀ y ∈ ys, p y = false) :
    (xs ++ ys).find? p = xs.find? p := by
  induction xs with
  | nil =>
    simp only [List.nil_append, List.find?_nil]
    induction ys with
    | nil => rfl
    | cons y ys ihy =>
      simp only [List.find?_cons, h y (List.mem_cons_self ..)]
      exact ihy (fun z hz => h z (List.mem_cons_of_mem _ hz))
  | cons x xs ih =>
    simp only [List.cons_append, List.find?_cons]
    cases p x with
    | true => rfl
    | false => exact ih

private theorem find?_filter_ne {α : Type} (q : List (Nat × α)) (t k : Nat) (hne : k ≠ t) :
    (q.filter (fun e => e.1 != t)).find? (fun e => e.1 == k) =
      q.find? (fun e => e.1 == k) := by
  induction q with
  | nil => rfl
  | cons e es ih =>
    simp only [List.filter_cons]
    by_cases het : e.1 = t
    · have h1 : (e.1 != t) = false := by simp [het]
      have h2 : (e.1 == k) = false := by
        rw [beq_eq_false_iff_ne]; omega
      simp only [h1, List.find?_cons, h2]
      exact ih
    · have h1 : (e.1 != t) = true := by simp [het]
      simp only [h1, ↓reduceIte, List.find?_cons]
      cases e.1 == k with
      | true => rfl
      | false => exact ih

private theorem find?_none_of_forall {α : Type} (p : α → Bool) (xs : List α)
    (h : ∀ x ∈ xs, p x = false) : xs.find? p = none := by
  induction xs with
  | nil => rfl
  | cons x xs ih =>
    simp only [List.find?_cons, h x (List.mem_cons_self ..)]
    exact ih (fun y hy => h y (List.mem_cons_of_mem _ hy))

private theorem step_matches {α : Type} (d t : Nat) (slots : List (Option α))
    (q : TicketQueue α) (hlen : slots.length = d) (hm : QueueMatches t slots q)
    (arrival : Option α) :
    let (outL, slots') := stepDelayLine slots arrival
    let (outQ, q') := stepTicketQueue d t q arrival
    outL = outQ ∧ slots'.length = d ∧ QueueMatches (t + 1) slots' q' := by
  obtain ⟨hfind, hrange⟩ := hm
  cases slots with
  | nil =>
    have hd0 : d = 0 := hlen.symm
    subst hd0
    have hqNil : q = [] := by
      cases q with
      | nil => rfl
      | cons e _ =>
        have hr := hrange e (List.mem_cons_self ..)
        simp at hr; omega
    subst hqNil
    cases arrival with
    | none =>
      refine ⟨rfl, rfl, ?_, fun e he => by simp at he⟩
      intro k hk; simp at hk
    | some v =>
      refine ⟨?_, rfl, ?_, ?_⟩
      · simp
      · intro k hk; simp at hk
      · intro e he
        simp at he
  | cons head tail =>
    have hlen' : (tail ++ [arrival]).length = d := by
      simp at hlen ⊢; omega
    refine ⟨?_, hlen', ?_, ?_⟩
    · have h0 := hfind 0 (Nat.zero_lt_succ _)
      simp only [Nat.add_zero, List.getElem_cons_zero] at h0
      cases arrival with
      | none => exact h0.symm
      | some v =>
        have hlt : t ≠ t + d := by simp at hlen; omega
        rw [find?_append_left _ q [(t + d, v)] (fun y hy => by
          simp at hy; rw [hy]; exact beq_eq_false_iff_ne.mpr (Ne.symm hlt))]
        exact h0.symm
    · intro k hk
      have hk_len : k < tail.length + 1 := by simp at hk; exact hk
      have hne : t + 1 + k ≠ t := by omega
      rw [find?_filter_ne _ t (t + 1 + k) hne]
      by_cases hlt : k < tail.length
      · have hidx : (tail ++ [arrival])[k] = tail[k] := List.getElem_append_left hlt
        rw [hidx]
        have hprev := hfind (k + 1) (Nat.succ_lt_succ hlt)
        simp only [List.getElem_cons_succ] at hprev
        have heqIdx : t + (k + 1) = t + 1 + k := by omega
        rw [heqIdx] at hprev
        cases arrival with
        | none => exact hprev
        | some v =>
          have hneqd : t + d ≠ t + 1 + k := by simp at hlen; omega
          rw [find?_append_left _ q [(t + d, v)] (fun y hy => by
            simp at hy; rw [hy]; exact beq_eq_false_iff_ne.mpr hneqd)]
          exact hprev
      · have hkeq : k = tail.length := by omega
        subst hkeq
        have hidx : (tail ++ [arrival])[tail.length] = arrival := by
          simp
        rw [hidx]
        have htd : t + 1 + tail.length = t + d := by simp at hlen; omega
        have hnone : q.find? (fun e => e.1 == t + 1 + tail.length) = none :=
          find?_none_of_forall _ q (fun e he => by
            have hr := hrange e he
            simp at hr
            exact beq_eq_false_iff_ne.mpr (by omega))
        cases arrival with
        | none => simp [hnone]
        | some v =>
          rw [find?_append_none _ q [(t + d, v)] hnone]
          simp [htd]
    · intro e he
      simp only [List.mem_filter, bne_iff_ne, ne_eq] at he
      obtain ⟨hmem, hne⟩ := he
      cases arrival with
      | none =>
        have hr := hrange e hmem
        simp at hr ⊢; omega
      | some v =>
        rcases List.mem_append.mp hmem with hq | hv
        · have hr := hrange e hq
          simp at hr ⊢; omega
        · simp at hv
          rw [hv]
          simp at hlen ⊢; omega

/-- Main W5 Eager Delay-Line vs Ticketed Delivery-Queue Equivalence Theorem:
    Starting empty at tick `t` with delay horizon `d`, the eager `d`-slot
    shift register and the event-driven ticketed queue deliver the EXACT same
    sequence of outputs on EVERY tick for ANY arrival stream! -/
theorem delayLine_equiv_ticketQueue {α : Type} (d t : Nat) (inputs : List (Option α)) :
    runDelayLine (List.replicate d none) inputs = runTicketQueue d t [] inputs := by
  have aux (t : Nat) (slots : List (Option α)) (q : TicketQueue α)
      (hlen : slots.length = d) (hm : QueueMatches t slots q) (xs : List (Option α)) :
      runDelayLine slots xs = runTicketQueue d t q xs := by
    induction xs generalizing t slots q with
    | nil => rfl
    | cons x xs ih =>
      simp only [runDelayLine, runTicketQueue]
      have hstep := step_matches d t slots q hlen hm x
      dsimp only at hstep
      obtain ⟨hout, hlen', hm'⟩ := hstep
      rw [hout, ih (t + 1) _ _ hlen' hm']
  apply aux t (List.replicate d none) [] (List.length_replicate)
  refine ⟨?_, fun _ h => nomatch h⟩
  intro k hk
  simp [List.getElem_replicate]

/-- W5 Negative Control: off-by-1 delivery horizon (`d = 1` vs `d = 2`)
    diverges immediately on the first arriving packet. -/
theorem delay_wrong_horizon_counterexample :
    runTicketQueue 2 0 ([] : TicketQueue Int) [some 42, none, none] ≠
    runTicketQueue 1 0 ([] : TicketQueue Int) [some 42, none, none] := by
  decide

end WrelaVerify.ReadEffectCone
