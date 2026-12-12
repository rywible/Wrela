/-
  WrelaSpec.Memory — segment lifecycle, 5×6 permission matrix,
  aliasing/bounds checks, and the exact state hash.
-/
import WrelaSpec.Types

namespace WrelaSpec

/-- The six buffer segments. -/
inductive Segment where
  | state | input | table | output | evalSeg | scratch
  deriving DecidableEq, Repr, Inhabited

/-- The five function kinds. -/
inductive FnKind where
  | pure | step | observe | evalFn | init
  deriving DecidableEq, Repr, Inhabited

inductive AccessPerm where
  | none | read | write
  deriving DecidableEq, Repr, Inhabited

/-- The frozen 5×6 permission matrix. `write` implies readable. -/
def canAccess : FnKind → Segment → AccessPerm
  | .pure,    .state => .none  | .pure,    .input => .read
  | .pure,    .table => .read  | .pure,    .output => .none
  | .pure,    .evalSeg => .none | .pure,   .scratch => .none
  | .step,    .state => .write | .step,    .input => .read
  | .step,    .table => .read  | .step,    .output => .write
  | .step,    .evalSeg => .write | .step,  .scratch => .write
  | .observe, .state => .read  | .observe, .input => .read
  | .observe, .table => .read  | .observe, .output => .write
  | .observe, .evalSeg => .none | .observe, .scratch => .read
  | .evalFn,  .state => .read  | .evalFn,  .input => .read
  | .evalFn,  .table => .read  | .evalFn,  .output => .read
  | .evalFn,  .evalSeg => .write | .evalFn, .scratch => .write
  | .init,    .state => .write | .init,    .input => .read
  | .init,    .table => .read  | .init,    .output => .write
  | .init,    .evalSeg => .write | .init,  .scratch => .write

def canRead (k : FnKind) (s : Segment) : Bool :=
  canAccess k s != .none

def canWrite (k : FnKind) (s : Segment) : Bool :=
  canAccess k s == .write

/-- Canonical segment sizes (bytes) frozen for the ABI. -/
def segSize : Segment → Nat
  | .state => 1024 | .input => 1024 | .table => 4096
  | .output => 1024 | .evalSeg => 256 | .scratch => 256

/-- Whole-program memory: one byte array per segment (a structure, so
    segment-wise equational lemmas hold by `cases`). -/
structure Mem where
  state : ByteArray
  input : ByteArray
  table : ByteArray
  output : ByteArray
  evalSeg : ByteArray
  scratch : ByteArray
  deriving DecidableEq, Inhabited

def zeroBytes (n : Nat) : ByteArray :=
  ofBytesList (List.replicate n 0)

def defaultMem : Mem where
  state := zeroBytes 1024
  input := zeroBytes 1024
  table := zeroBytes 4096
  output := zeroBytes 1024
  evalSeg := zeroBytes 256
  scratch := zeroBytes 256

def getSeg : Mem → Segment → ByteArray
  | m, .state => m.state
  | m, .input => m.input
  | m, .table => m.table
  | m, .output => m.output
  | m, .evalSeg => m.evalSeg
  | m, .scratch => m.scratch

def setSeg : Mem → Segment → ByteArray → Mem
  | m, .state, bs => { m with state := bs }
  | m, .input, bs => { m with input := bs }
  | m, .table, bs => { m with table := bs }
  | m, .output, bs => { m with output := bs }
  | m, .evalSeg, bs => { m with evalSeg := bs }
  | m, .scratch, bs => { m with scratch := bs }

theorem getSeg_setSeg_ne {m : Mem} {s t : Segment} (h : s ≠ t)
    (bs : ByteArray) : getSeg (setSeg m s bs) t = getSeg m t := by
  cases s <;> cases t <;> simp_all [getSeg, setSeg]

theorem getSeg_setSeg_self (m : Mem) (s : Segment) (bs : ByteArray) :
    getSeg (setSeg m s bs) s = bs := by
  cases s <;> rfl

/-- A typed byte slice into one segment. -/
structure SliceRef where
  seg : Segment
  off : Nat
  len : Nat
  deriving DecidableEq, Repr, Inhabited

namespace SliceRef

def inBounds (m : Mem) (s : SliceRef) : Bool :=
  s.off + s.len ≤ (byteList (getSeg m s.seg)).length

def slicesDisjoint (a b : SliceRef) : Bool :=
  if a.seg = b.seg then
    (a.off + a.len ≤ b.off) || (b.off + b.len ≤ a.off)
  else true

theorem disjoint_of_ne_seg {a b : SliceRef} (h : a.seg ≠ b.seg) :
    a.slicesDisjoint b = true := by
  unfold slicesDisjoint
  rw [if_neg (by simp [h])]

theorem disjoint_refl_of_empty (a : SliceRef) (h : a.len = 0) :
    a.slicesDisjoint a = true := by
  unfold slicesDisjoint
  simp [h]

end SliceRef

/-- Load `len` bytes at `off` from a segment, `none` if out of bounds. -/
def loadBytes (m : Mem) (s : SliceRef) : Option ByteArray :=
  if s.inBounds m then
    some (ofBytesList
      (((byteList (getSeg m s.seg)).drop s.off).take s.len))
  else none

theorem loadBytes_none_of_oob {m : Mem} {s : SliceRef}
    (h : ¬ s.inBounds m) : loadBytes m s = none := by
  unfold loadBytes; rw [if_neg h]

theorem loadBytes_some_length {m : Mem} {s : SliceRef} {bs : ByteArray}
    (h : loadBytes m s = some bs) : (byteList bs).length = s.len := by
  unfold loadBytes at h
  by_cases hb : s.inBounds m
  · rw [if_pos hb] at h
    injection h with h
    rw [← h, byteList_ofBytesList]
    have hle : s.off + s.len ≤ (byteList (getSeg m s.seg)).length := by
      unfold SliceRef.inBounds at hb
      exact of_decide_eq_true hb
    simp [List.length_take, List.length_drop]
    omega
  · rw [if_neg hb] at h; cases h

/-- Write bytes into a segment at `off` (list-level, so the bytes outside
    the written range are definitionally the untouched prefix/suffix). -/
def writeSegBytes (m : Mem) (s : SliceRef) (bs : List UInt8) : Mem :=
  let cur := byteList (getSeg m s.seg)
  let next := cur.take s.off ++ bs ++ cur.drop (s.off + bs.length)
  setSeg m s.seg (ofBytesList next)

theorem writeSegBytes_other_seg {m : Mem} {s : SliceRef}
    {t : Segment} (h : s.seg ≠ t) (bs : List UInt8) :
    getSeg (writeSegBytes m s bs) t = getSeg m t :=
  getSeg_setSeg_ne h _

theorem writeSegBytes_length {m : Mem} {s : SliceRef} {bs : List UInt8}
    (h : s.off + bs.length ≤ (byteList (getSeg m s.seg)).length) :
    (byteList (getSeg (writeSegBytes m s bs) s.seg)).length
      = (byteList (getSeg m s.seg)).length := by
  unfold writeSegBytes
  rw [getSeg_setSeg_self, byteList_ofBytesList]
  simp only [List.length_append, List.length_take, List.length_drop]
  omega

/-- Permission- and bounds-checked store. Writing requires the
    `write` permission and an in-bounds slice of exactly the byte
    count being stored. -/
def storeBytes (k : FnKind) (m : Mem) (s : SliceRef)
    (bs : ByteArray) : Option Mem :=
  if canWrite k s.seg && s.inBounds m && (byteList bs).length == s.len then
    some (writeSegBytes m s (byteList bs))
  else none

theorem storeBytes_preserves_other_seg {k : FnKind} {m m' : Mem}
    {s : SliceRef} {bs : ByteArray} {t : Segment} (hseg : s.seg ≠ t)
    (h : storeBytes k m s bs = some m') :
    getSeg m' t = getSeg m t := by
  unfold storeBytes at h
  by_cases hc : canWrite k s.seg && s.inBounds m && (byteList bs).length == s.len
  · rw [if_pos hc] at h
    injection h with h
    rw [← h]
    exact writeSegBytes_other_seg hseg _
  · rw [if_neg hc] at h; cases h

theorem storeBytes_some_perm {k : FnKind} {m m' : Mem}
    {s : SliceRef} {bs : ByteArray}
    (h : storeBytes k m s bs = some m') : canWrite k s.seg = true := by
  unfold storeBytes at h
  by_cases hc : canWrite k s.seg && s.inBounds m && (byteList bs).length == s.len
  · have h3 : (canWrite k s.seg = true ∧ s.inBounds m = true) ∧
        ((byteList bs).length == s.len) = true := by simpa using hc
    exact h3.1.1
  · rw [if_neg hc] at h; cases h

/-- FNV-1a 64 over the state segment: the exact byte-level hash that
    the host computes after every `step`. -/
def stateHashBytes (bs : ByteArray) : BitVec 64 :=
  (byteList bs).foldl (fun h b =>
    BitVec.ofNat 64 (((h ^^^ BitVec.ofNat 64 b.toNat).toNat *
      1099511628211) % 2 ^ 64))
    (BitVec.ofNat 64 14695981039346656037)

def stateHash (m : Mem) : BitVec 64 :=
  stateHashBytes (getSeg m .state)

theorem stateHash_depends_only_on_state {a b : Mem}
    (h : getSeg a .state = getSeg b .state) :
    stateHash a = stateHash b := by
  unfold stateHash; rw [h]

theorem scratch_store_preserves_stateHash {k : FnKind} {m m' : Mem}
    {s : SliceRef} {bs : ByteArray}
    (hseg : s.seg = .scratch)
    (h : storeBytes k m s bs = some m') :
    stateHash m' = stateHash m := by
  apply stateHash_depends_only_on_state
  have hne : s.seg ≠ Segment.state := by rw [hseg]; decide
  exact storeBytes_preserves_other_seg hne h

theorem eval_store_preserves_stateHash {k : FnKind} {m m' : Mem}
    {s : SliceRef} {bs : ByteArray}
    (hseg : s.seg = .evalSeg)
    (h : storeBytes k m s bs = some m') :
    stateHash m' = stateHash m := by
  apply stateHash_depends_only_on_state
  have hne : s.seg ≠ Segment.state := by rw [hseg]; decide
  exact storeBytes_preserves_other_seg hne h

/-! Permission-matrix laws. -/

theorem pure_never_writes (s : Segment) : canAccess .pure s ≠ .write := by
  cases s <;> decide

theorem pure_can_write_false (s : Segment) : canWrite .pure s = false := by
  cases s <;> rfl

theorem step_writes_state : canWrite .step .state = true := rfl
theorem observe_cannot_write_state : canWrite .observe .state = false := rfl
theorem write_implies_read (k : FnKind) (s : Segment) :
    canWrite k s = true → canRead k s = true := by
  unfold canWrite canRead
  cases k <;> cases s <;> simp [canAccess]

end WrelaSpec
