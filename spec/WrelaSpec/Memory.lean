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

/-- The frozen 5×6 permission matrix. `write` implies readable.
    The `table` segment is read-only during execution for every kind:
    it is populated by comptime elaboration (`@bake_lut4`/`@init`
    initializers produce bytes that the host installs before any
    function runs), not by writes from executing code. -/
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
  state := zeroBytes (segSize .state)
  input := zeroBytes (segSize .input)
  table := zeroBytes (segSize .table)
  output := zeroBytes (segSize .output)
  evalSeg := zeroBytes (segSize .evalSeg)
  scratch := zeroBytes (segSize .scratch)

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
  /-- Ownership: `true` for `&mut` slices. Loads through any slice and
      stores through `&mut` slices must not alias a live `&mut`. -/
  isMut : Bool
  deriving DecidableEq, Repr, Inhabited

namespace SliceRef

def inBounds (m : Mem) (s : SliceRef) : Bool :=
  s.off + s.len ≤ (byteList (getSeg m s.seg)).length

def slicesDisjoint (a b : SliceRef) : Bool :=
  if a.len = 0 || b.len = 0 then true
  else if a.seg = b.seg then
    (a.off + a.len ≤ b.off) || (b.off + b.len ≤ a.off)
  else true

theorem disjoint_of_ne_seg {a b : SliceRef} (h : a.seg ≠ b.seg) :
    a.slicesDisjoint b = true := by
  by_cases ha0 : a.len = 0
  · simp [slicesDisjoint, ha0]
  · by_cases hb0 : b.len = 0
    · simp [slicesDisjoint, hb0]
    · unfold slicesDisjoint
      rw [ite_eq_right (by simp [ha0, hb0]), ite_eq_right h]

theorem disjoint_refl_of_empty (a : SliceRef) (h : a.len = 0) :
    a.slicesDisjoint a = true := by
  unfold slicesDisjoint
  simp [h]

theorem disjoint_empty_left {a b : SliceRef} (h : a.len = 0) :
    a.slicesDisjoint b = true := by
  unfold slicesDisjoint
  simp [h]

theorem disjoint_empty_right {a b : SliceRef} (h : b.len = 0) :
    a.slicesDisjoint b = true := by
  unfold slicesDisjoint
  simp [h]

/-- `outer` fully contains `inner` (same segment, inner range inside). -/
def containsSlice (outer inner : SliceRef) : Bool :=
  decide (outer.seg = inner.seg) && decide (outer.off ≤ inner.off) &&
    decide (inner.off + inner.len ≤ outer.off + outer.len)

/-- A load through `s` may alias a live `&mut` slice only when that
    `&mut` slice fully contains `s` (loading through one's own mutable
    borrow); partial overlaps with any live `&mut` are rejected. -/
def disjointFromLiveMut (s : SliceRef) (live : List SliceRef) : Bool :=
  live.all (fun o =>
    !(o.isMut) || s.slicesDisjoint o || containsSlice o s)

end SliceRef

/-- Load `len` bytes at `off` from a segment. Requires the read
    permission for `k`, in-bounds, and disjointness from every live
    `&mut` slice in `live`; `none` otherwise. -/
def loadBytes (k : FnKind) (m : Mem) (s : SliceRef)
    (live : List SliceRef) : Option ByteArray :=
  if canRead k s.seg && s.inBounds m && SliceRef.disjointFromLiveMut s live then
    some (ofBytesList
      (((byteList (getSeg m s.seg)).drop s.off).take s.len))
  else none

theorem loadBytes_none_of_oob {k : FnKind} {m : Mem} {s : SliceRef}
    {live : List SliceRef}
    (h : ¬ s.inBounds m) : loadBytes k m s live = none := by
  unfold loadBytes
  rw [ite_eq_right (by simp [h])]

theorem loadBytes_none_of_no_perm {k : FnKind} {m : Mem} {s : SliceRef}
    {live : List SliceRef}
    (h : ¬ canRead k s.seg) : loadBytes k m s live = none := by
  unfold loadBytes
  rw [ite_eq_right (by simp [h])]

theorem loadBytes_some_inBounds {k : FnKind} {m : Mem} {s : SliceRef}
    {live : List SliceRef} {bs : ByteArray}
    (h : loadBytes k m s live = some bs) : s.inBounds m = true := by
  unfold loadBytes at h
  by_cases hb : canRead k s.seg && s.inBounds m && SliceRef.disjointFromLiveMut s live
  · have h3 : (canRead k s.seg = true ∧ s.inBounds m = true) ∧
        SliceRef.disjointFromLiveMut s live = true := by
      simpa using hb
    exact h3.1.2
  · rw [ite_eq_right hb] at h; cases h

theorem loadBytes_some_length {k : FnKind} {m : Mem} {s : SliceRef}
    {live : List SliceRef} {bs : ByteArray}
    (h : loadBytes k m s live = some bs) : (byteList bs).length = s.len := by
  unfold loadBytes at h
  by_cases hb : canRead k s.seg && s.inBounds m && SliceRef.disjointFromLiveMut s live
  · rw [ite_eq_left hb] at h
    injection h with h
    rw [← h, byteList_ofBytesList]
    have hle : s.off + s.len ≤ (byteList (getSeg m s.seg)).length := by
      have hb2 : s.inBounds m = true := by
        have h3 : (canRead k s.seg = true ∧ s.inBounds m = true) ∧
            SliceRef.disjointFromLiveMut s live = true := by
          simpa using hb
        exact h3.1.2
      unfold SliceRef.inBounds at hb2
      exact of_decide_eq_true hb2
    simp [List.length_take, List.length_drop]
    omega
  · rw [ite_eq_right hb] at h; cases h

theorem loadBytes_some_disjoint_mut {k : FnKind} {m : Mem} {s o : SliceRef}
    {live : List SliceRef} {bs : ByteArray}
    (h : loadBytes k m s live = some bs) (ho : o ∈ live) (hm : o.isMut)
    : (s.slicesDisjoint o || SliceRef.containsSlice o s) = true := by
  unfold loadBytes at h
  by_cases hb : canRead k s.seg && s.inBounds m &&
      SliceRef.disjointFromLiveMut s live
  · have h3 : SliceRef.disjointFromLiveMut s live = true := by
      have h4 : (canRead k s.seg = true ∧ s.inBounds m = true) ∧
          SliceRef.disjointFromLiveMut s live = true := by
        simpa using hb
      exact h4.2
    have hall := List.all_eq_true.mp h3 o ho
    simp [hm] at hall
    simpa using hall
  · rw [ite_eq_right hb] at h; cases h

theorem pure_loadBytes_state_none (m : Mem) (s : SliceRef)
    (live : List SliceRef) :
    s.seg = .state → loadBytes .pure m s live = none := by
  intro hs
  apply loadBytes_none_of_no_perm
  rw [hs]
  decide

/-- INTERNAL building block: write bytes into a segment at `off`
    (list-level, so bytes outside the written range are definitionally
    the untouched prefix/suffix). This performs no permission, bounds
    or aliasing checks; the only checked entry points are
    `loadBytes`/`storeBytes` below. -/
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

/-- Permission-, bounds- and aliasing-checked store: the target slice
    must have the `write` permission, be in bounds, have exactly the
    stored byte count, and be disjoint from every slice in `others`
    (the caller's live slices). -/
def storeBytesDisjoint (k : FnKind) (m : Mem) (s : SliceRef)
    (bs : ByteArray) (others : List SliceRef) : Option Mem :=
  if s.isMut && canWrite k s.seg && s.inBounds m &&
      (byteList bs).length == s.len &&
      others.all (SliceRef.slicesDisjoint s) then
    some (writeSegBytes m s (byteList bs))
  else none

/-- Checked store protecting the caller's live slices. This is the
    only store entry point: every store must name the slices that
    stay live across it, and aliasing against them is rejected. -/
def storeBytes (k : FnKind) (m : Mem) (s : SliceRef)
    (bs : ByteArray) (others : List SliceRef) : Option Mem :=
  storeBytesDisjoint k m s bs others

theorem storeBytesDisjoint_preserves_other_seg {k : FnKind} {m m' : Mem}
    {s : SliceRef} {bs : ByteArray} {others : List SliceRef} {t : Segment}
    (hseg : s.seg ≠ t)
    (h : storeBytesDisjoint k m s bs others = some m') :
    getSeg m' t = getSeg m t := by
  unfold storeBytesDisjoint at h
  by_cases hc : s.isMut && canWrite k s.seg && s.inBounds m &&
      (byteList bs).length == s.len &&
      others.all (SliceRef.slicesDisjoint s)
  · rw [ite_eq_left hc] at h
    injection h with h
    rw [← h]
    exact writeSegBytes_other_seg hseg _
  · rw [ite_eq_right hc] at h; cases h

theorem storeBytes_preserves_other_seg {k : FnKind} {m m' : Mem}
    {s : SliceRef} {bs : ByteArray} {others : List SliceRef} {t : Segment}
    (hseg : s.seg ≠ t)
    (h : storeBytes k m s bs others = some m') :
    getSeg m' t = getSeg m t :=
  storeBytesDisjoint_preserves_other_seg hseg h

theorem storeBytesDisjoint_some_perm {k : FnKind} {m m' : Mem}
    {s : SliceRef} {bs : ByteArray} {others : List SliceRef}
    (h : storeBytesDisjoint k m s bs others = some m') :
    canWrite k s.seg = true := by
  unfold storeBytesDisjoint at h
  by_cases hc : s.isMut && canWrite k s.seg && s.inBounds m &&
      (byteList bs).length == s.len &&
      others.all (SliceRef.slicesDisjoint s)
  · have h3 : (((s.isMut = true ∧ canWrite k s.seg = true) ∧
        s.inBounds m = true) ∧ (byteList bs).length = s.len) ∧
      ∀ x ∈ others, s.slicesDisjoint x = true := by
      simpa using hc
    exact h3.1.1.1.2
  · rw [ite_eq_right hc] at h; cases h

theorem storeBytes_some_perm {k : FnKind} {m m' : Mem}
    {s : SliceRef} {bs : ByteArray} {others : List SliceRef}
    (h : storeBytes k m s bs others = some m') : canWrite k s.seg = true :=
  storeBytesDisjoint_some_perm h

theorem storeBytes_some_mut {k : FnKind} {m m' : Mem}
    {s : SliceRef} {bs : ByteArray} {others : List SliceRef}
    (h : storeBytes k m s bs others = some m') : s.isMut = true := by
  unfold storeBytes storeBytesDisjoint at h
  by_cases hc : s.isMut && canWrite k s.seg && s.inBounds m &&
      (byteList bs).length == s.len &&
      others.all (SliceRef.slicesDisjoint s)
  · have h3 : (((s.isMut = true ∧ canWrite k s.seg = true) ∧
        s.inBounds m = true) ∧ (byteList bs).length = s.len) ∧
      ∀ x ∈ others, s.slicesDisjoint x = true := by
      simpa using hc
    exact h3.1.1.1.1
  · rw [ite_eq_right hc] at h; cases h

theorem storeBytes_immutable_none {k : FnKind} {m : Mem}
    {s : SliceRef} {bs : ByteArray} {others : List SliceRef}
    (h : s.isMut = false) :
    storeBytes k m s bs others = none := by
  unfold storeBytes storeBytesDisjoint
  rw [ite_eq_right (by simp [h])]

theorem storeBytesDisjoint_some_disjoint {k : FnKind} {m m' : Mem}
    {s o : SliceRef} {bs : ByteArray} {others : List SliceRef}
    (h : storeBytesDisjoint k m s bs others = some m') (ho : o ∈ others) :
    s.slicesDisjoint o = true := by
  unfold storeBytesDisjoint at h
  by_cases hc : s.isMut && canWrite k s.seg && s.inBounds m &&
      (byteList bs).length == s.len &&
      others.all (SliceRef.slicesDisjoint s)
  · have h3 : (((s.isMut = true ∧ canWrite k s.seg = true) ∧
        s.inBounds m = true) ∧ (byteList bs).length = s.len) ∧
      ∀ x ∈ others, s.slicesDisjoint x = true := by
      simpa using hc
    exact h3.2 o ho
  · rw [ite_eq_right hc] at h; cases h

/-- FNV-1a 64 over the state segment: the exact byte-level hash that
    the host recomputes after every `step`. -/
def stateHashBytes (bs : ByteArray) : BitVec 64 :=
  (byteList bs).foldl (fun h b =>
    BitVec.ofNat 64 (((h ^^^ BitVec.ofNat 64 b.toNat).toNat *
      1099511628211) % 2 ^ 64))
    (BitVec.ofNat 64 14695981039346656037)

def stateHash (m : Mem) : BitVec 64 :=
  stateHashBytes (getSeg m .state)

theorem stateHashBytes_empty :
    stateHashBytes (ofBytesList []) = BitVec.ofNat 64 14695981039346656037 := by
  decide

theorem stateHashBytes_zero_byte :
    stateHashBytes (ofBytesList [0]) =
      BitVec.ofNat 64 12638153115695167455 := by
  decide

theorem stateHash_depends_only_on_state {a b : Mem}
    (h : getSeg a .state = getSeg b .state) :
    stateHash a = stateHash b := by
  unfold stateHash; rw [h]

theorem scratch_store_preserves_stateHash {k : FnKind} {m m' : Mem}
    {s : SliceRef} {bs : ByteArray} {others : List SliceRef}
    (hseg : s.seg = .scratch)
    (h : storeBytes k m s bs others = some m') :
    stateHash m' = stateHash m := by
  apply stateHash_depends_only_on_state
  have hne : s.seg ≠ Segment.state := by rw [hseg]; decide
  exact storeBytes_preserves_other_seg hne h

theorem eval_store_preserves_stateHash {k : FnKind} {m m' : Mem}
    {s : SliceRef} {bs : ByteArray} {others : List SliceRef}
    (hseg : s.seg = .evalSeg)
    (h : storeBytes k m s bs others = some m') :
    stateHash m' = stateHash m := by
  apply stateHash_depends_only_on_state
  have hne : s.seg ≠ Segment.state := by rw [hseg]; decide
  exact storeBytes_preserves_other_seg hne h

theorem defaultMem_seg_length (s : Segment) :
    (byteList (getSeg defaultMem s)).length = segSize s := by
  cases s with
  | state =>
      show (byteList (zeroBytes (segSize .state))).length = segSize .state
      unfold zeroBytes
      rw [byteList_ofBytesList, List.length_replicate]
  | input =>
      show (byteList (zeroBytes (segSize .input))).length = segSize .input
      unfold zeroBytes
      rw [byteList_ofBytesList, List.length_replicate]
  | table =>
      show (byteList (zeroBytes (segSize .table))).length = segSize .table
      unfold zeroBytes
      rw [byteList_ofBytesList, List.length_replicate]
  | output =>
      show (byteList (zeroBytes (segSize .output))).length = segSize .output
      unfold zeroBytes
      rw [byteList_ofBytesList, List.length_replicate]
  | evalSeg =>
      show (byteList (zeroBytes (segSize .evalSeg))).length = segSize .evalSeg
      unfold zeroBytes
      rw [byteList_ofBytesList, List.length_replicate]
  | scratch =>
      show (byteList (zeroBytes (segSize .scratch))).length = segSize .scratch
      unfold zeroBytes
      rw [byteList_ofBytesList, List.length_replicate]

/-! Segment lifecycle invariant: segments have fixed canonical sizes
    for the whole program lifetime (no segment ever grows or shrinks;
    `memory.grow` is rejected by the audited-Wasm decoder in Phase 7). -/

/-- Parameterized well-formedness of a whole-program memory under any
    segment-size table `sz : Segment → Nat`. -/
def Mem.WFSz (sz : Segment → Nat) (m : Mem) : Prop :=
  ∀ s : Segment, (byteList (getSeg m s)).length = sz s

/-- Well-formedness of a whole-program memory: every segment has its
    canonical frozen size. -/
def Mem.WF (m : Mem) : Prop :=
  m.WFSz segSize

theorem defaultMem_WF : defaultMem.WF :=
  fun s => defaultMem_seg_length s

theorem setSeg_WFSz {sz : Segment → Nat} {m : Mem} (hm : m.WFSz sz)
    {s : Segment} {bs : ByteArray} (hbs : (byteList bs).length = sz s) :
    (setSeg m s bs).WFSz sz := by
  intro t
  by_cases hts : t = s
  · subst hts
    rw [getSeg_setSeg_self]
    exact hbs
  · have hne : s ≠ t := fun h => hts h.symm
    rw [getSeg_setSeg_ne hne]
    exact hm t

theorem setSeg_WF {m : Mem} (hm : m.WF) {s : Segment} {bs : ByteArray}
    (hbs : (byteList bs).length = segSize s) :
    (setSeg m s bs).WF :=
  setSeg_WFSz hm hbs

theorem writeSegBytes_WFSz {sz : Segment → Nat} {m : Mem} (hm : m.WFSz sz)
    {s : SliceRef} {bs : List UInt8}
    (h : s.off + bs.length ≤ (byteList (getSeg m s.seg)).length) :
    (writeSegBytes m s bs).WFSz sz := by
  intro t
  by_cases hts : t = s.seg
  · subst hts
    rw [writeSegBytes_length h]
    exact hm _
  · have hne : s.seg ≠ t := fun he => hts he.symm
    rw [writeSegBytes_other_seg hne]
    exact hm t

theorem writeSegBytes_WF {m : Mem} (hm : m.WF) {s : SliceRef}
    {bs : List UInt8}
    (h : s.off + bs.length ≤ (byteList (getSeg m s.seg)).length) :
    (writeSegBytes m s bs).WF :=
  writeSegBytes_WFSz hm h

theorem storeBytes_WFSz {sz : Segment → Nat} {k : FnKind} {m m' : Mem} (hm : m.WFSz sz)
    {s : SliceRef} {bs : ByteArray} {others : List SliceRef}
    (h : storeBytes k m s bs others = some m') : m'.WFSz sz := by
  unfold storeBytes storeBytesDisjoint at h
  by_cases hc : s.isMut && canWrite k s.seg && s.inBounds m &&
      (byteList bs).length == s.len &&
      others.all (SliceRef.slicesDisjoint s)
  · rw [ite_eq_left hc] at h
    injection h with h
    rw [← h]
    apply writeSegBytes_WFSz hm
    have h3 : (((s.isMut = true ∧ canWrite k s.seg = true) ∧
        s.inBounds m = true) ∧ (byteList bs).length = s.len) ∧
      ∀ x ∈ others, s.slicesDisjoint x = true := by
      simpa using hc
    have hlen : (byteList bs).length = s.len := h3.1.2
    have hb2 : s.inBounds m = true := h3.1.1.2
    unfold SliceRef.inBounds at hb2
    have hle := of_decide_eq_true hb2
    omega
  · rw [ite_eq_right hc] at h; cases h

theorem storeBytes_WF {k : FnKind} {m m' : Mem} (hm : m.WF)
    {s : SliceRef} {bs : ByteArray} {others : List SliceRef}
    (h : storeBytes k m s bs others = some m') : m'.WF :=
  storeBytes_WFSz hm h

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
