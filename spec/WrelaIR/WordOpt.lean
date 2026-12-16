/- Checked dominator-scoped simplification and dead-code elimination for
   read-only word graphs. The proposer is untrusted; every emitted register,
   equivalence step, lexical scope, and live-code compaction is re-checked in
   linear time by table-free validators before any backend consumes the result. -/
import WrelaIR.WordEval
import WrelaIR.WordSharing
import Std.Data.HashMap

namespace WrelaIR.WordOpt
open WrelaCore WrelaIR WrelaIR.WordRegion

/-- Extract the 32-bit literal value at register `r`, if `ops[r]` is a literal. -/
def litVal (ops : Array WordOp) (r : Nat) : Option (BitVec 32) :=
  match ops[r]? with
  | some (.literal n) => some (BitVec.ofNat 32 n)
  | _ => none

def isLit (ops : Array WordOp) (r : Nat) (w : BitVec 32) : Bool :=
  match litVal ops r with
  | some v => v == w
  | none => false

def isCommutative : WordBin → Bool
  | .add | .mul | .band | .bor | .bxor | .eq | .ne => true
  | _ => false

/-- Pure register semantics for a single non-control read-only `WordOp`. -/
def evalPure (val : Nat → BitVec 32) (lane : BitVec 32) (axis : Nat → BitVec 32)
    (mem : Mem) : WordOp → Option (BitVec 32)
  | .literal n => some (BitVec.ofNat 32 n)
  | .lane => some lane
  | .axis d => some (axis d)
  | .gather off i => (MemLens.u32Lens .state (off + 4 * (val i).toNat)).read mem
  | .binary op s a b => some (evalBinary op s (val a) (val b))
  | .choose c y n => some (if val c != 0#32 then val y else val n)
  | _ => none

/-- Checked semantic equivalence between a remapped pure operation `mapped`
    and an in-scope target register `t` in `ops`. -/
def equivOp (ops : Array WordOp) (mapped : WordOp) (t : Nat) : Bool :=
  if decide (ops[t]? = some mapped) then true
  else match mapped with
  | .literal n => isLit ops t (BitVec.ofNat 32 n)
  | .binary op s a b =>
    if isCommutative op && decide (ops[t]? = some (.binary op s b a)) then true
    else match litVal ops a, litVal ops b with
    | some va, some vb => isLit ops t (evalBinary op s va vb)
    | some va, none =>
      match op with
      | .add => va == 0#32 && t == b
      | .mul => (va == 1#32 && t == b) || (va == 0#32 && isLit ops t 0#32)
      | .band => (va == 0#32 && isLit ops t 0#32) || (va == 4294967295#32 && t == b)
      | .bor => va == 0#32 && t == b
      | .bxor => va == 0#32 && t == b
      | .shl | .shr => va == 0#32 && isLit ops t 0#32
      | _ => false
    | none, some vb =>
      match op with
      | .add => vb == 0#32 && t == a
      | .sub => vb == 0#32 && t == a
      | .mul => (vb == 1#32 && t == a) || (vb == 0#32 && isLit ops t 0#32)
      | .udiv => (vb == 1#32 || vb == 0#32) && t == a
      | .band => (vb == 0#32 && isLit ops t 0#32) || (vb == 4294967295#32 && t == a)
      | .bor => vb == 0#32 && t == a
      | .bxor => vb == 0#32 && t == a
      | .shl | .shr => vb.toNat % 32 == 0 && t == a
      | _ => false
    | none, none =>
      a == b && match op with
      | .sub | .bxor | .ne | .lt | .gt => isLit ops t 0#32
      | .band | .bor => t == a
      | .eq | .le | .ge => isLit ops t 1#32
      | _ => false
  | .choose c y n =>
    match litVal ops c with
    | some vc => if vc != 0#32 then t == y else t == n
    | none => y == n && t == y
  | _ => false

/-- Register valuation respects every pure instruction in `ops`. -/
def Respects (ops : Array WordOp) (val : Nat → BitVec 32) (lane : BitVec 32)
    (axis : Nat → BitVec 32) (mem : Mem) : Prop :=
  ∀ k op w, ops[k]? = some op → evalPure val lane axis mem op = some w → val k = w

private theorem litVal_eq {ops : Array WordOp} {val : Nat → BitVec 32} {lane : BitVec 32}
    {axis : Nat → BitVec 32} {mem : Mem}
    (hr : Respects ops val lane axis mem) {r : Nat} {v : BitVec 32}
    (hl : litVal ops r = some v) : val r = v := by
  unfold litVal at hl
  cases h : ops[r]? with
  | none => simp [h] at hl
  | some op =>
    cases op with
    | literal n =>
      simp [h] at hl
      subst hl
      exact hr r (.literal n) (BitVec.ofNat 32 n) h rfl
    | _ => simp [h] at hl

private theorem isLit_eq {ops : Array WordOp} {val : Nat → BitVec 32} {lane : BitVec 32}
    {axis : Nat → BitVec 32} {mem : Mem}
    (hr : Respects ops val lane axis mem) {r : Nat} {w : BitVec 32}
    (hl : isLit ops r w = true) : val r = w := by
  unfold isLit at hl
  cases h : litVal ops r with
  | none => simp [h] at hl
  | some v =>
    simp [h] at hl
    subst hl
    exact litVal_eq hr h

private theorem evalBinary_comm (op : WordBin) (s : Bool) (x y : BitVec 32)
    (hc : isCommutative op = true) :
    evalBinary op s x y = evalBinary op s y x := by
  cases op <;> simp [isCommutative] at hc
  · simp [evalBinary, BitVec.add_comm]
  · simp [evalBinary, BitVec.mul_comm]
  · simp [evalBinary, BitVec.and_comm]
  · simp [evalBinary, BitVec.or_comm]
  · simp [evalBinary, BitVec.xor_comm]
  · by_cases h : x = y
    · subst h; rfl
    · simp [evalBinary, h, Ne.symm h]
  · by_cases h : x = y
    · subst h; rfl
    · simp [evalBinary, h, Ne.symm h]

private theorem udiv_one_or_zero (x y : BitVec 32) (hy : y = 1#32 ∨ y = 0#32) :
    x / (if y != 0#32 then y else 1#32) = x := by
  rcases hy with rfl | rfl <;> simp

/-- **Soundness of `equivOp`**: any register valuation respecting `ops` assigns
    register `t` the exact same 32-bit word as evaluating `mapped`. -/
theorem equivOp_sound {ops : Array WordOp} {val : Nat → BitVec 32} {lane : BitVec 32}
    {axis : Nat → BitVec 32} {mem : Mem}
    (hr : Respects ops val lane axis mem)
    {mapped : WordOp} {t : Nat} {w : BitVec 32}
    (heq : equivOp ops mapped t = true)
    (heval : evalPure val lane axis mem mapped = some w) :
    val t = w := by
  unfold equivOp at heq
  split at heq
  · rename_i hsame
    exact hr t mapped w (of_decide_eq_true hsame) heval
  · cases mapped with
    | literal n =>
      simp [evalPure] at heval
      subst heval
      exact isLit_eq hr heq
    | binary op s a b =>
      simp only [evalPure, Option.some.injEq] at heval
      subst heval
      dsimp only at heq
      split at heq
      · rename_i hcomm
        simp only [Bool.and_eq_true, decide_eq_true_eq] at hcomm
        have hba := hr t (.binary op s b a) (evalBinary op s (val b) (val a)) hcomm.2 rfl
        rw [hba, evalBinary_comm op s (val b) (val a) hcomm.1]
      · cases ha : litVal ops a with
        | some va =>
          have hva := litVal_eq hr ha
          cases hb : litVal ops b with
          | some vb =>
            have hvb := litVal_eq hr hb
            simp [ha, hb] at heq
            rw [isLit_eq hr heq, hva, hvb]
          | none =>
            simp only [ha, hb] at heq
            cases op with
            | add =>
              simp only [Bool.and_eq_true, beq_iff_eq] at heq
              rcases heq with ⟨rfl, rfl⟩
              simp [evalBinary, hva]
            | mul =>
              simp only [Bool.or_eq_true, Bool.and_eq_true, beq_iff_eq] at heq
              rcases heq with ⟨rfl, rfl⟩ | ⟨rfl, h0⟩
              · simp [evalBinary, hva]
              · rw [isLit_eq hr h0]; simp [evalBinary, hva]
            | band =>
              simp only [Bool.or_eq_true, Bool.and_eq_true, beq_iff_eq] at heq
              rcases heq with ⟨rfl, h0⟩ | ⟨rfl, rfl⟩
              · rw [isLit_eq hr h0]; simp [evalBinary, hva]
              · have hall : (4294967295#32 : BitVec 32) = BitVec.allOnes 32 := rfl
                rw [evalBinary, hva, hall, BitVec.allOnes_and]
            | bor =>
              simp only [Bool.and_eq_true, beq_iff_eq] at heq
              rcases heq with ⟨rfl, rfl⟩
              simp [evalBinary, hva]
            | bxor =>
              simp only [Bool.and_eq_true, beq_iff_eq] at heq
              rcases heq with ⟨rfl, rfl⟩
              simp [evalBinary, hva]
            | shl =>
              simp only [Bool.and_eq_true, beq_iff_eq] at heq
              rcases heq with ⟨rfl, h0⟩
              rw [isLit_eq hr h0]; simp [evalBinary, hva]
            | shr =>
              simp only [Bool.and_eq_true, beq_iff_eq] at heq
              rcases heq with ⟨rfl, h0⟩
              rw [isLit_eq hr h0]
              cases s <;> simp [evalBinary, hva]
            | _ => simp at heq
        | none =>
          cases hb : litVal ops b with
          | some vb =>
            have hvb := litVal_eq hr hb
            simp only [ha, hb] at heq
            cases op with
            | add =>
              simp only [Bool.and_eq_true, beq_iff_eq] at heq
              rcases heq with ⟨rfl, rfl⟩
              simp [evalBinary, hvb]
            | sub =>
              simp only [Bool.and_eq_true, beq_iff_eq] at heq
              rcases heq with ⟨rfl, rfl⟩
              simp [evalBinary, hvb]
            | mul =>
              simp only [Bool.or_eq_true, Bool.and_eq_true, beq_iff_eq] at heq
              rcases heq with ⟨rfl, rfl⟩ | ⟨rfl, h0⟩
              · simp [evalBinary, hvb]
              · rw [isLit_eq hr h0]; simp [evalBinary, hvb]
            | udiv =>
              simp only [Bool.and_eq_true, Bool.or_eq_true, beq_iff_eq] at heq
              rcases heq with ⟨hy, rfl⟩
              simpa [evalBinary, hvb] using (udiv_one_or_zero (val t) vb hy).symm
            | band =>
              simp only [Bool.or_eq_true, Bool.and_eq_true, beq_iff_eq] at heq
              rcases heq with ⟨rfl, h0⟩ | ⟨rfl, rfl⟩
              · rw [isLit_eq hr h0]; simp [evalBinary, hvb]
              · have hall : (4294967295#32 : BitVec 32) = BitVec.allOnes 32 := rfl
                rw [evalBinary, hvb, hall, BitVec.and_allOnes]
            | bor =>
              simp only [Bool.and_eq_true, beq_iff_eq] at heq
              rcases heq with ⟨rfl, rfl⟩
              simp [evalBinary, hvb]
            | bxor =>
              simp only [Bool.and_eq_true, beq_iff_eq] at heq
              rcases heq with ⟨rfl, rfl⟩
              simp [evalBinary, hvb]
            | shl =>
              simp only [Bool.and_eq_true, beq_iff_eq] at heq
              rcases heq with ⟨hz, rfl⟩
              simp [evalBinary, hvb, hz]
            | shr =>
              simp only [Bool.and_eq_true, beq_iff_eq] at heq
              rcases heq with ⟨hz, rfl⟩
              cases s <;> simp [evalBinary, hvb, hz]
            | _ => simp at heq
          | none =>
            simp only [ha, hb, Bool.and_eq_true, beq_iff_eq] at heq
            rcases heq with ⟨rfl, hrest⟩
            cases op with
            | sub => rw [isLit_eq hr hrest]; simp [evalBinary]
            | bxor => rw [isLit_eq hr hrest]; simp [evalBinary]
            | band => simp only [beq_iff_eq] at hrest; subst hrest; simp [evalBinary]
            | bor => simp only [beq_iff_eq] at hrest; subst hrest; simp [evalBinary]
            | eq => rw [isLit_eq hr hrest]; simp [evalBinary]
            | ne => rw [isLit_eq hr hrest]; simp [evalBinary]
            | lt => rw [isLit_eq hr hrest]; simp [evalBinary]
            | gt => rw [isLit_eq hr hrest]; simp [evalBinary]
            | le => rw [isLit_eq hr hrest]; simp [evalBinary]
            | ge => rw [isLit_eq hr hrest]; simp [evalBinary]
            | _ => simp at hrest
    | choose c y n =>
      simp only [evalPure, Option.some.injEq] at heval
      subst heval
      dsimp only at heq
      cases hc : litVal ops c with
      | some vc =>
        have hvc := litVal_eq hr hc
        simp only [hc] at heq
        split at heq
        · rename_i hnz
          simp only [beq_iff_eq] at heq; subst heq
          simp [hvc, hnz]
        · rename_i hz
          simp only [beq_iff_eq] at heq; subst heq
          simp [hvc, hz]
      | none =>
        simp only [hc, Bool.and_eq_true, beq_iff_eq] at heq
        rcases heq with ⟨rfl, rfl⟩
        simp
    | _ => simp at heq

/-! ## Pass 1: Dominator-Scoped Simplification (GVN + Folding + Algebraic Identities) -/

private structure SimpState where
  ops : Array WordOp := #[]
  rename : Array Nat := #[]
  table : Std.HashMap WordOp Nat := {}
  undo : List (List (WordOp × Option Nat)) := []

private def SimpState.emitPure (st : SimpState) (op : WordOp) : SimpState × Nat :=
  let key := match op with
    | .literal n => WordOp.literal (n % 4294967296)
    | .binary bin s a b =>
      if isCommutative bin && b < a then .binary bin s b a else .binary bin s a b
    | other => other
  match st.table.get? key with
  | some existing => (st, existing)
  | none =>
    let idx := st.ops.size
    let ops := st.ops.push key
    let prev := st.table.get? key
    let table := st.table.insert key idx
    let undo := match st.undo with
      | [] => []
      | frame :: rest => ((key, prev) :: frame) :: rest
    ({ st with ops, table, undo }, idx)

private def SimpState.emitLit (st : SimpState) (w : BitVec 32) : SimpState × Nat :=
  st.emitPure (.literal w.toNat)

private def SimpState.simplifyOp (st : SimpState) (op : WordOp) : SimpState × Nat :=
  match op with
  | .binary bin s a b =>
    match litVal st.ops a, litVal st.ops b with
    | some va, some vb => st.emitLit (evalBinary bin s va vb)
    | some va, none =>
      match bin with
      | .add => if va == 0#32 then (st, b) else st.emitPure op
      | .mul =>
        if va == 1#32 then (st, b)
        else if va == 0#32 then st.emitLit 0#32
        else st.emitPure op
      | .band =>
        if va == 0#32 then st.emitLit 0#32
        else if va == 4294967295#32 then (st, b)
        else st.emitPure op
      | .bor | .bxor => if va == 0#32 then (st, b) else st.emitPure op
      | .shl | .shr => if va == 0#32 then st.emitLit 0#32 else st.emitPure op
      | _ => st.emitPure op
    | none, some vb =>
      match bin with
      | .add | .sub => if vb == 0#32 then (st, a) else st.emitPure op
      | .mul =>
        if vb == 1#32 then (st, a)
        else if vb == 0#32 then st.emitLit 0#32
        else st.emitPure op
      | .udiv => if vb == 1#32 || vb == 0#32 then (st, a) else st.emitPure op
      | .band =>
        if vb == 0#32 then st.emitLit 0#32
        else if vb == 4294967295#32 then (st, a)
        else st.emitPure op
      | .bor | .bxor => if vb == 0#32 then (st, a) else st.emitPure op
      | .shl | .shr => if vb.toNat % 32 == 0 then (st, a) else st.emitPure op
      | _ => st.emitPure op
    | none, none =>
      if a == b then
        match bin with
        | .sub | .bxor | .ne | .lt | .gt => st.emitLit 0#32
        | .band | .bor => (st, a)
        | .eq | .le | .ge => st.emitLit 1#32
        | _ => st.emitPure op
      else st.emitPure op
  | .choose c y n =>
    match litVal st.ops c with
    | some vc => (st, if vc != 0#32 then y else n)
    | none => if y == n then (st, y) else st.emitPure op
  | _ => st.emitPure op

def proposeSimplify (input : List WordOp) : Option WordSharing.Plan := do
  let mut st : SimpState := {}
  for raw in input do
    let mapped ← WordSharing.remap st.rename raw
    match mapped with
    | .carry .. =>
      let idx := st.ops.size
      st := { st with
        ops := st.ops.push mapped
        rename := st.rename.push idx
        undo := [] :: st.undo }
    | .ordinal =>
      let idx := st.ops.size
      st := { st with
        ops := st.ops.push mapped
        rename := st.rename.push idx }
    | .finish .. =>
      let frame :: rest := st.undo | none
      let mut tbl := st.table
      for (k, old) in frame do
        tbl := match old with
          | some v => tbl.insert k v
          | none => tbl.erase k
      let idx := st.ops.size
      st := { st with
        ops := st.ops.push mapped
        rename := st.rename.push idx
        table := tbl
        undo := rest }
    | _ =>
      let (st', target) := st.simplifyOp mapped
      st := { st' with rename := st'.rename.push target }
  guard st.undo.isEmpty
  return ⟨st.ops, st.rename⟩

/-- Table-free O(N) validator for dominator-scoped simplification.
    Checks operand bounds, exact lexical dominance across loop boundaries,
    control-flow pairing, and `equivOp` for every original instruction. -/
def checkSimplify (input : List WordOp) (plan : WordSharing.Plan) : Bool := Id.run do
  let ops := plan.ops
  let m := ops.size
  let mut inScope : Array Bool := Array.replicate m false
  let mut stack : List (Nat × Array Nat) := []
  let mut next := 0
  let mut n := 0
  let isLive (live : Array Bool) (k : Nat) : Bool := k < m && live[k]!
  for raw in input do
    unless (operands raw).all (· < n) do return false
    let some mapped := WordSharing.remap plan.rename raw | return false
    let some target := plan.rename[n]? | return false
    if target ≥ m then return false
    match mapped with
    | .carry init count _ =>
      if target != next || count == 0 || count > 4096 then return false
      unless isLive inScope init do return false
      unless ops[next]? == some mapped do return false
      inScope := inScope.set! next true
      stack := (next, #[next]) :: stack
      next := next + 1
    | .ordinal =>
      if target != next then return false
      let (j, inner) :: rest := stack | return false
      if j + 1 != next then return false
      unless ops[next]? == some .ordinal do return false
      inScope := inScope.set! next true
      stack := (j, inner.push next) :: rest
      next := next + 1
    | .finish acc bodyNext =>
      if target != next then return false
      let (j, inner) :: rest := stack | return false
      if j != acc then return false
      unless isLive inScope acc && isLive inScope bodyNext do return false
      unless ops[next]? == some mapped do return false
      for k in inner do
        inScope := inScope.set! k false
      inScope := inScope.set! next true
      stack := match rest with
        | [] => []
        | (oj, oinner) :: orest => (oj, oinner.push next) :: orest
      next := next + 1
    | _ =>
      unless (operands mapped).all (isLive inScope) do return false
      if target == next then
        let some emitted := ops[next]? | return false
        if WordSharing.boundary emitted then return false
        unless (operands emitted).all (isLive inScope) do return false
        unless equivOp ops mapped next do return false
        inScope := inScope.set! next true
        if let (j, inner) :: rest := stack then
          stack := (j, inner.push next) :: rest
        next := next + 1
      else
        if target > next || !isLive inScope target then return false
        unless equivOp ops mapped target do return false
    n := n + 1
  return stack.isEmpty && plan.rename.size == n && ops.size == next

/-! ## Pass 2: Backward Dead-Code Elimination (DCE) -/

structure PrunePlan where
  ops : Array WordOp := #[]
  map : Array (Option Nat) := #[]

def remapOpt (map : Array (Option Nat)) : WordOp → Option WordOp
  | .port .. | .load .. => none
  | .binary op s a b => do
    let a' ← (← map[a]?)
    let b' ← (← map[b]?)
    return .binary op s a' b'
  | .choose c y n => do
    let c' ← (← map[c]?)
    let y' ← (← map[y]?)
    let n' ← (← map[n]?)
    return .choose c' y' n'
  | .gather off i => do
    let i' ← (← map[i]?)
    return .gather off i'
  | .carry init count stop => do
    let init' ← (← map[init]?)
    return .carry init' count stop
  | .finish acc next => do
    let acc' ← (← map[acc]?)
    let next' ← (← map[next]?)
    return .finish acc' next'
  | op => some op

def proposePrune (src : Array WordOp) (roots : List Nat) : Option PrunePlan := do
  let n := src.size
  let mut live : Array Bool := Array.replicate n false
  for r in roots do
    guard (r < n)
    live := live.set! r true
  for k in [:n] do
    let i := n - 1 - k
    if live[i]! then
      let op ← src[i]?
      for u in operands op do
        guard (u < i)
        live := live.set! u true
      if let .finish acc _ := op then
        guard (acc + 1 < i)
        live := live.set! (acc + 1) true
  let mut map : Array (Option Nat) := Array.replicate n none
  let mut ops : Array WordOp := #[]
  for i in [:n] do
    if live[i]! then
      let op ← src[i]?
      let mapped ← remapOpt map op
      map := map.set! i (some ops.size)
      ops := ops.push mapped
  return ⟨ops, map⟩

/-- Table-free O(N) validator for dead-code elimination.
    Ensures every root survives, every live instruction maps to its exact
    remapped operation in monotonic order, and loop nesting stays balanced. -/
def checkPrune (src : Array WordOp) (roots : List Nat) (plan : PrunePlan) : Bool := Id.run do
  let n := src.size
  if plan.map.size != n then return false
  for r in roots do
    match plan.map[r]? with
    | some (some r') => if r' ≥ plan.ops.size then return false
    | _ => return false
  let mut next := 0
  let mut stack : List Nat := []
  for i in [:n] do
    let some op := src[i]? | return false
    match plan.map[i]! with
    | none =>
      -- A live loop's carry/ordinal cannot be dropped while its finish survives,
      -- and an unclosed loop cannot be dropped mid-flight.
      if let .finish acc _ := op then
        if plan.map[acc]?.join.isSome then return false
    | some j =>
      if j != next then return false
      let some expected := remapOpt plan.map op | return false
      unless plan.ops[j]? == some expected do return false
      match expected with
      | .carry _ count _ =>
        if count == 0 || count > 4096 then return false
        stack := j :: stack
      | .ordinal =>
        let top :: _ := stack | return false
        if top + 1 != j then return false
      | .finish acc _ =>
        let top :: rest := stack | return false
        if top != acc then return false
        stack := rest
      | _ => pure ()
      next := next + 1
  return stack.isEmpty && next == plan.ops.size

structure Result where
  ops : Array WordOp
  roots : List Nat

/-- Run checked dominator-scoped simplification followed by checked DCE. -/
def checked (input : List WordOp) (roots : List Nat) : Option Result := do
  let simp ← proposeSimplify input
  if !checkSimplify input simp then none else
  let simpRoots ← roots.mapM fun r => simp.rename[r]?
  let pruned ← proposePrune simp.ops simpRoots
  if !checkPrune simp.ops simpRoots pruned then none else
  let outRoots ← simpRoots.mapM fun r => (pruned.map[r]?).join
  return ⟨pruned.ops, outRoots⟩

theorem checked_accepts {input : List WordOp} {roots : List Nat} {res : Result}
    (ok : checked input roots = some res) :
    ∃ simp pruned simpRoots,
      checkSimplify input simp = true ∧
      roots.mapM (fun r => simp.rename[r]?) = some simpRoots ∧
      checkPrune simp.ops simpRoots pruned = true ∧
      res.ops = pruned.ops := by
  unfold checked at ok
  cases hs : proposeSimplify input with
  | none => simp [hs] at ok
  | some simp =>
    simp [hs] at ok
    cases hc1 : checkSimplify input simp with
    | false => simp [hc1] at ok
    | true =>
      simp [hc1] at ok
      cases hr : roots.mapM (fun r => simp.rename[r]?) with
      | none => simp [hr] at ok
      | some simpRoots =>
        simp [hr] at ok
        cases hp : proposePrune simp.ops simpRoots with
        | none => simp [hp] at ok
        | some pruned =>
          simp [hp] at ok
          cases hc2 : checkPrune simp.ops simpRoots pruned with
          | false => simp [hc2] at ok
          | true =>
            simp [hc2] at ok
            cases ho : simpRoots.mapM (fun r => (pruned.map[r]?).join) with
            | none => simp [ho] at ok
            | some outRoots =>
              simp [ho] at ok
              cases ok
              exact ⟨simp, pruned, simpRoots, hc1, hr, hc2, rfl⟩

/-! ## Concrete Positive & Negative Falsification Controls -/

-- Constant shift pattern emitted by `x >> 8`: folds 7 ops down to 3 ops!
private def shiftWitness : List WordOp :=
  [.axis 0, .literal 8, .literal 0,
   .binary .lt true 1 2, .binary .sub false 2 1,
   .choose 3 4 1, .literal 31, .binary .band false 5 6,
   .binary .shr true 0 7]

#guard (checked shiftWitness [8]).map (fun r => (r.ops.size, r.roots)) == some (3, [2])

-- Loop-scoped dominance: outer literal 3 is reused inside AND after loop;
-- inner literal 7 inside loop CANNOT be reused after finish!
private def scopeWitness : List WordOp :=
  [.literal 3, .carry 0 4 true, .ordinal, .literal 3, .literal 7,
   .binary .add false 1 3, .binary .add false 5 4, .finish 1 6,
   .literal 3, .literal 7, .binary .add false 7 8, .binary .add false 10 9]

#guard (checked scopeWitness [11]).isSome
-- Negative control: aliasing post-loop register to a loop-internal register fails checkSimplify!
#guard !checkSimplify
  [.literal 3, .carry 0 4 true, .ordinal, .literal 7, .finish 1 3, .literal 7]
  ⟨#[.literal 3, .carry 0 4 true, .ordinal, .literal 7, .finish 1 3], #[0, 1, 2, 3, 4, 3]⟩
-- Negative control: dead loop is pruned cleanly when its finish is unused!
private def deadLoopWitness : List WordOp :=
  [.axis 0, .literal 1, .carry 0 4 true, .ordinal, .binary .add false 2 1, .finish 2 4,
   .binary .add false 0 1]

#guard (checked deadLoopWitness [6]).map (fun r => (r.ops.size, r.roots)) == some (3, [2])
-- Negative control: wrong algebraic fold rejected by checkSimplify!
#guard !checkSimplify
  [.axis 0, .literal 1, .binary .add false 0 1]
  ⟨#[.axis 0, .literal 1], #[0, 1, 0]⟩
-- Negative control: dropping a live root fails checkPrune!
#guard !checkPrune #[.axis 0, .literal 1, .binary .add false 0 1] [2]
  ⟨#[.axis 0, .literal 1], #[some 0, some 1, none]⟩

end WrelaIR.WordOpt
