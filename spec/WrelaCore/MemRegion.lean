/-
  WrelaCore.MemRegion — CompCert-Style Typed Byte-Interval Frame Algebra (Phase 33).

  Following Leroy & Blazy (JAR 2008) and Appel & Blazy (TPHOLs 2007), models
  Wrela's six fixed linear segments as disjoint byte blocks with typed
  `MemLens` projections and four universal `@[simp]` read/write frame laws:
  1. `readSpan_writeSpan_same`
  2. `readSpan_writeSpan_disjoint`
  3. `writeSpan_commute_disjoint` (both `Mem` and `stateHash`)
  4. `writeSpan_preserves_WFLayout`

  ZERO forbidden TCB tokens.
-/
import WrelaCore.WordRing

namespace WrelaCore

/-! ## 1. Six Linear Segments, `Mem`, `stateHash`, and `MemoryLayout` -/

/-- The six buffer segments of every Wrela cartridge. -/
inductive Segment where
  | state | input | table | output | evalSeg | scratch
  deriving DecidableEq, Repr, Inhabited

/-- Canonical micro-cartridge segment sizes (bytes). -/
def segSize : Segment → Nat
  | .state => 1024 | .input => 1024 | .table => 4096
  | .output => 1024 | .evalSeg => 256 | .scratch => 256

/-- Whole-program memory: one `ByteArray` per segment. -/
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

@[simp] theorem getSeg_setSeg_ne {m : Mem} {s t : Segment} (h : s ≠ t)
    (bs : ByteArray) : getSeg (setSeg m s bs) t = getSeg m t := by
  cases s <;> cases t <;> simp_all [getSeg, setSeg]

@[simp] theorem getSeg_setSeg_self (m : Mem) (s : Segment) (bs : ByteArray) :
    getSeg (setSeg m s bs) s = bs := by
  cases s <;> rfl

theorem setSeg_setSeg_comm {m : Mem} {s t : Segment} (h : s ≠ t)
    (bs1 bs2 : ByteArray) :
    setSeg (setSeg m s bs1) t bs2 = setSeg (setSeg m t bs2) s bs1 := by
  cases s <;> cases t <;> simp_all [setSeg]

theorem setSeg_setSeg_self (m : Mem) (s : Segment) (bs1 bs2 : ByteArray) :
    setSeg (setSeg m s bs1) s bs2 = setSeg m s bs2 := by
  cases s <;> rfl

/-- FNV-1a 64 over a raw byte array. -/
def stateHashBytes (bs : ByteArray) : BitVec 64 :=
  (byteList bs).foldl (fun h b =>
    BitVec.ofNat 64 (((h ^^^ BitVec.ofNat 64 b.toNat).toNat *
      1099511628211) % 2 ^ 64))
    (BitVec.ofNat 64 14695981039346656037)

def stateHashArray (bs : ByteArray) : BitVec 64 :=
  (bs.data.foldl (fun (h : UInt64) b => (h ^^^ b.toUInt64) * 1099511628211)
    14695981039346656037).toBitVec

@[csimp] theorem stateHashBytes_eq_array : @stateHashBytes = @stateHashArray := by
  funext bs
  unfold stateHashArray stateHashBytes byteList
  rw [← Array.foldl_toList]
  apply List.foldl_hom UInt64.toBitVec
  intro x y
  apply BitVec.toNat_inj.mp
  simp only [UInt64.toNat_toBitVec, UInt64.toNat_mul, UInt64.toNat_xor,
    UInt8.toNat_toUInt64, BitVec.toNat_ofNat, BitVec.toNat_xor, Nat.mod_mod]
  have lt : y.toNat < 2 ^ 64 := Nat.lt_trans y.toNat_lt (by decide : 256 < 2 ^ 64)
  rw [Nat.mod_eq_of_lt lt]
  rfl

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

/-- Parameterized memory well-formedness under segment size table `sz`. -/
def Mem.WFSz (sz : Segment → Nat) (m : Mem) : Prop :=
  ∀ s : Segment, (byteList (getSeg m s)).length = sz s

/-- Frozen micro-cartridge memory well-formedness. -/
def Mem.WF (m : Mem) : Prop :=
  m.WFSz segSize

theorem defaultMem_seg_length (s : Segment) :
    (byteList (getSeg defaultMem s)).length = segSize s := by
  cases s <;> simp [defaultMem, getSeg, zeroBytes, byteList_ofBytesList]

theorem defaultMem_WF : defaultMem.WF :=
  fun s => defaultMem_seg_length s

theorem setSeg_WFSz {sz : Segment → Nat} {m : Mem} (hm : m.WFSz sz)
    {s : Segment} {bs : ByteArray} (hbs : (byteList bs).length = sz s) :
    (setSeg m s bs).WFSz sz := by
  intro t
  by_cases hts : t = s
  · subst hts; rw [getSeg_setSeg_self]; exact hbs
  · have hne : s ≠ t := fun h => hts h.symm
    rw [getSeg_setSeg_ne hne]; exact hm t

theorem setSeg_WF {m : Mem} (hm : m.WF) {s : Segment} {bs : ByteArray}
    (hbs : (byteList bs).length = segSize s) :
    (setSeg m s bs).WF :=
  setSeg_WFSz hm hbs

/-- Explicit 6-segment 64-byte-aligned byte-capacity descriptor plus AST proof ceiling. -/
structure MemoryLayout where
  stateBytes : Nat
  inputBytes : Nat
  tableBytes : Nat
  outputBytes : Nat
  evalBytes : Nat
  scratchBytes : Nat
  maxAstNodes : Nat := 16384
  deriving DecidableEq, Repr

def MemoryLayout.totalBytes (L : MemoryLayout) : Nat :=
  L.stateBytes + L.inputBytes + L.tableBytes + L.outputBytes + L.evalBytes + L.scratchBytes

def wasmPagesOf (L : MemoryLayout) : Nat :=
  (L.totalBytes + 65535) / 65536

def segSizeOf (L : MemoryLayout) : Segment → Nat
  | .state => L.stateBytes
  | .input => L.inputBytes
  | .table => L.tableBytes
  | .output => L.outputBytes
  | .evalSeg => L.evalBytes
  | .scratch => L.scratchBytes

def segBaseOf (L : MemoryLayout) : Segment → Nat
  | .state => 0
  | .input => L.stateBytes
  | .table => L.stateBytes + L.inputBytes
  | .output => L.stateBytes + L.inputBytes + L.tableBytes
  | .evalSeg => L.stateBytes + L.inputBytes + L.tableBytes + L.outputBytes
  | .scratch => L.stateBytes + L.inputBytes + L.tableBytes + L.outputBytes + L.evalBytes

def MemoryLayout.valid (L : MemoryLayout) : Bool :=
  decide (L.stateBytes > 0) && decide (L.stateBytes % 64 = 0) &&
  decide (L.inputBytes > 0) && decide (L.inputBytes % 64 = 0) &&
  decide (L.tableBytes > 0) && decide (L.tableBytes % 64 = 0) &&
  decide (L.outputBytes > 0) && decide (L.outputBytes % 64 = 0) &&
  decide (L.evalBytes > 0) && decide (L.evalBytes % 64 = 0) &&
  decide (L.scratchBytes > 0) && decide (L.scratchBytes % 64 = 0) &&
  decide (L.totalBytes ≤ 4294967296) &&
  decide (L.tableBytes ≤ 268435456) &&
  decide (L.maxAstNodes > 0) &&
  decide (L.maxAstNodes ≤ 16384)

def MemoryLayout.defaultMicro : MemoryLayout :=
  { stateBytes := 1024
    inputBytes := 1024
    tableBytes := 4096
    outputBytes := 1024
    evalBytes := 256
    scratchBytes := 256
    maxAstNodes := 16384 }

def MemoryLayout.tierLDesktop : MemoryLayout :=
  { stateBytes := 67108864
    inputBytes := 65536
    tableBytes := 134217728
    outputBytes := 65536
    evalBytes := 4096
    scratchBytes := 65536
    maxAstNodes := 16384 }

theorem defaultMicro_valid : MemoryLayout.defaultMicro.valid = true := by decide
theorem tierLDesktop_valid : MemoryLayout.tierLDesktop.valid = true := by decide

theorem segSizeOf_defaultMicro (s : Segment) :
    segSizeOf MemoryLayout.defaultMicro s = segSize s := by
  cases s <;> rfl

theorem wasmPagesOf_defaultMicro :
    wasmPagesOf MemoryLayout.defaultMicro = 1 := rfl

theorem segBaseOf_add_segSizeOf_le (L : MemoryLayout) (s : Segment) :
    segBaseOf L s + segSizeOf L s ≤ L.totalBytes := by
  cases s <;> simp only [segBaseOf, segSizeOf, MemoryLayout.totalBytes] <;> omega

theorem totalBytes_le_wasmPages (L : MemoryLayout) :
    L.totalBytes ≤ wasmPagesOf L * 65536 := by
  unfold wasmPagesOf; omega

theorem wasmPagesOf_pos_of_valid (L : MemoryLayout) (hL : L.valid = true) :
    0 < wasmPagesOf L := by
  unfold MemoryLayout.valid at hL
  simp only [Bool.and_eq_true, decide_eq_true_eq] at hL
  unfold wasmPagesOf MemoryLayout.totalBytes; omega

theorem wasmPagesOf_le_65536_of_valid (L : MemoryLayout) (hL : L.valid = true) :
    wasmPagesOf L ≤ 65536 := by
  unfold MemoryLayout.valid at hL
  simp only [Bool.and_eq_true, decide_eq_true_eq] at hL
  unfold wasmPagesOf; omega

theorem segBaseOf_lt_2p32_of_valid (L : MemoryLayout) (hL : L.valid = true) (s : Segment) :
    segBaseOf L s < 4294967296 := by
  unfold MemoryLayout.valid at hL
  simp only [Bool.and_eq_true, decide_eq_true_eq] at hL
  have h1 := segBaseOf_add_segSizeOf_le L s
  cases s <;> simp only [segSizeOf] at h1 <;> omega

theorem tableBytes_le_of_valid (L : MemoryLayout) (hL : L.valid = true) :
    L.tableBytes ≤ 268435456 := by
  unfold MemoryLayout.valid at hL
  simp only [Bool.and_eq_true, decide_eq_true_eq] at hL
  exact hL.1.1.2

theorem maxAstNodes_le_of_valid (L : MemoryLayout) (hL : L.valid = true) :
    L.maxAstNodes ≤ 16384 := by
  unfold MemoryLayout.valid at hL
  simp only [Bool.and_eq_true, decide_eq_true_eq] at hL
  exact hL.2

theorem segDisjoint_of_valid (L : MemoryLayout) (hL : L.valid = true)
    (s1 s2 : Segment) (hne : s1 ≠ s2) :
    (segBaseOf L s1 + segSizeOf L s1 ≤ segBaseOf L s2 ∨
     segBaseOf L s2 + segSizeOf L s2 ≤ segBaseOf L s1) ∧
    segBaseOf L s1 + segSizeOf L s1 ≤ wasmPagesOf L * 65536 ∧
    segBaseOf L s2 + segSizeOf L s2 ≤ wasmPagesOf L * 65536 ∧
    wasmPagesOf L ≤ 65536 := by
  have h1 := Nat.le_trans (segBaseOf_add_segSizeOf_le L s1) (totalBytes_le_wasmPages L)
  have h2 := Nat.le_trans (segBaseOf_add_segSizeOf_le L s2) (totalBytes_le_wasmPages L)
  refine ⟨?_, h1, h2, wasmPagesOf_le_65536_of_valid L hL⟩
  cases s1 <;> cases s2
  all_goals first
    | exact False.elim (hne rfl)
    | (left; simp only [segBaseOf, segSizeOf]; omega)
    | (right; simp only [segBaseOf, segSizeOf]; omega)

abbrev Mem.WFLayout (L : MemoryLayout) (m : Mem) : Prop :=
  m.WFSz (segSizeOf L)

theorem mem_WFLayout_defaultMicro_iff (m : Mem) :
    m.WFLayout MemoryLayout.defaultMicro ↔ m.WF := by
  constructor
  · intro h s; have hs := h s; rwa [segSizeOf_defaultMicro] at hs
  · intro h s; rw [segSizeOf_defaultMicro]; exact h s

def defaultMemLayout (L : MemoryLayout) : Mem where
  state := zeroBytes L.stateBytes
  input := zeroBytes L.inputBytes
  table := zeroBytes L.tableBytes
  output := zeroBytes L.outputBytes
  evalSeg := zeroBytes L.evalBytes
  scratch := zeroBytes L.scratchBytes

/-! ## 2. General List-Slice Frame Algebra (Arbitrary Widths) -/

/-- Replace the subslice `[off, off + enc.length)` of `bs` with `enc`. -/
def spliceSlice {α : Type} (bs : List α) (off : Nat) (enc : List α) : List α :=
  bs.take off ++ enc ++ bs.drop (off + enc.length)

theorem spliceSlice_length {α : Type} (bs enc : List α) (off : Nat)
    (hle : off + enc.length ≤ bs.length) :
    (spliceSlice bs off enc).length = bs.length := by
  unfold spliceSlice
  simp only [List.length_append, List.length_take, List.length_drop]
  omega

theorem list_drop_take_write_same {α : Type} (bs enc : List α) (off w : Nat)
    (henc : enc.length = w) (hle : off + w ≤ bs.length) :
    (((bs.take off ++ enc ++ bs.drop (off + w)).drop off).take w) = enc := by
  have hlen : (bs.take off ++ enc ++ bs.drop (off + w)).length = bs.length := by
    simp only [List.length_append, List.length_take, List.length_drop, henc]; omega
  have ht : (bs.take off).length = off := by simp [List.length_take]; omega
  apply List.ext_getElem
  · simp only [List.length_take, List.length_drop, hlen, henc]; omega
  · intro i h1 h2
    simp only [List.getElem_take, List.getElem_drop]
    rw [List.getElem_append_left (by simp [ht, henc]; omega),
        List.getElem_append_right (by omega)]
    congr 1; omega

theorem list_drop_take_write_disj {α : Type} (bs enc : List α) (offW wW offR wR : Nat)
    (henc : enc.length = wW) (hle : offW + wW ≤ bs.length)
    (hdisj : wW = 0 ∨ wR = 0 ∨ offW + wW ≤ offR ∨ offR + wR ≤ offW) :
    (((bs.take offW ++ enc ++ bs.drop (offW + wW)).drop offR).take wR) =
    (bs.drop offR).take wR := by
  rcases hdisj with hwW | hwR | hle_disj | hge_disj
  · subst hwW
    have henc0 : enc = [] := List.eq_nil_of_length_eq_zero henc
    subst henc0
    simp only [List.append_nil, Nat.add_zero, List.take_append_drop]
  · subst hwR; simp
  · have hlen : (bs.take offW ++ enc ++ bs.drop (offW + wW)).length = bs.length := by
      simp only [List.length_append, List.length_take, List.length_drop, henc]; omega
    have ht : (bs.take offW).length = offW := by simp [List.length_take]; omega
    apply List.ext_getElem
    · simp only [List.length_take, List.length_drop, hlen]
    · intro i h1 h2
      simp only [List.getElem_take, List.getElem_drop]
      rw [List.getElem_append_right (by simp [ht, henc]; omega), List.getElem_drop]
      congr 1; simp [ht, henc]; omega
  · have hlen : (bs.take offW ++ enc ++ bs.drop (offW + wW)).length = bs.length := by
      simp only [List.length_append, List.length_take, List.length_drop, henc]; omega
    have ht : (bs.take offW).length = offW := by simp [List.length_take]; omega
    apply List.ext_getElem
    · simp only [List.length_take, List.length_drop, hlen]
    · intro i h1 h2
      simp only [List.getElem_take, List.getElem_drop]
      have hi_lt : i < wR := by simp only [List.length_take] at h1; omega
      rw [List.getElem_append_left (by simp [ht, henc]; omega),
          List.getElem_append_left (by omega), List.getElem_take]

theorem spliceSlice_getElem {α : Type} (bs enc : List α) (off k : Nat)
    (hle : off + enc.length ≤ bs.length) (hk : k < bs.length) :
    (spliceSlice bs off enc)[k]'(by rw [spliceSlice_length bs enc off hle]; exact hk) =
    if h1 : off ≤ k ∧ k < off + enc.length then
      enc[k - off]'(by omega)
    else
      bs[k]'hk := by
  have ht : (bs.take off).length = off := by simp [List.length_take]; omega
  unfold spliceSlice
  by_cases h1 : off ≤ k ∧ k < off + enc.length
  · rw [dite_eq_left h1]
    rw [List.getElem_append_left (by simp [ht]; omega),
        List.getElem_append_right (by omega)]
    congr 1; omega
  · rw [dite_eq_right h1]
    by_cases hlt : k < off
    · rw [List.getElem_append_left (by simp [ht]; omega),
          List.getElem_append_left (by omega), List.getElem_take]
    · have hge : off + enc.length ≤ k := by omega
      rw [List.getElem_append_right (by simp [ht]; omega), List.getElem_drop]
      congr 1; simp [ht]; omega

theorem list_write_commute_disj {α : Type} (bs bs1 bs2 : List α) (off1 off2 : Nat)
    (h1 : off1 + bs1.length ≤ bs.length) (h2 : off2 + bs2.length ≤ bs.length)
    (hdisj : bs1.length = 0 ∨ bs2.length = 0 ∨
             off1 + bs1.length ≤ off2 ∨ off2 + bs2.length ≤ off1) :
    spliceSlice (spliceSlice bs off1 bs1) off2 bs2 =
    spliceSlice (spliceSlice bs off2 bs2) off1 bs1 := by
  have hl1 : (spliceSlice bs off1 bs1).length = bs.length := spliceSlice_length bs bs1 off1 h1
  have hl2 : (spliceSlice bs off2 bs2).length = bs.length := spliceSlice_length bs bs2 off2 h2
  have hl12 : (spliceSlice (spliceSlice bs off1 bs1) off2 bs2).length = bs.length := by
    rw [spliceSlice_length _ _ _ (by omega), hl1]
  have hl21 : (spliceSlice (spliceSlice bs off2 bs2) off1 bs1).length = bs.length := by
    rw [spliceSlice_length _ _ _ (by omega), hl2]
  apply List.ext_getElem
  · omega
  · intro k hk1 hk2
    have hk : k < bs.length := by omega
    rw [spliceSlice_getElem (spliceSlice bs off1 bs1) bs2 off2 k (by omega) (by omega)]
    rw [spliceSlice_getElem (spliceSlice bs off2 bs2) bs1 off1 k (by omega) (by omega)]
    by_cases hc2 : off2 ≤ k ∧ k < off2 + bs2.length
    · rw [dite_eq_left hc2]
      have hnc1 : ¬ (off1 ≤ k ∧ k < off1 + bs1.length) := by omega
      rw [dite_eq_right hnc1]
      rw [spliceSlice_getElem bs bs2 off2 k h2 hk, dite_eq_left hc2]
    · rw [dite_eq_right hc2]
      rw [spliceSlice_getElem bs bs1 off1 k h1 hk]
      by_cases hc1 : off1 ≤ k ∧ k < off1 + bs1.length
      · rw [dite_eq_left hc1, dite_eq_left hc1]
      · rw [dite_eq_right hc1, dite_eq_right hc1]
        rw [spliceSlice_getElem bs bs2 off2 k h2 hk, dite_eq_right hc2]

/-! ## 3. `ByteSpan`, `Mem.readSpan`, `Mem.writeSpan`, and Four Universal Frame Laws -/

/-- A contiguous byte interval `[off, off + len)` inside one memory segment. -/
structure ByteSpan where
  seg : Segment
  off : Nat
  len : Nat
  deriving DecidableEq, Repr, Inhabited

/-- Segment extent in the list model. The executable check must not
    materialize an entire segment to check the address of a single word. -/
def segmentLength (m : Mem) (s : Segment) := (byteList (getSeg m s)).length

@[inline] def segmentSize (m : Mem) (s : Segment) := (getSeg m s).size

@[csimp] theorem segmentLength_eq_size : @segmentLength = @segmentSize := by
  funext m s
  simp [segmentLength,segmentSize,byteList]

namespace ByteSpan

/-- Two spans are disjoint if they lie in different segments, either has zero length,
    or their byte intervals do not overlap. -/
def disjoint (a b : ByteSpan) : Bool :=
  if a.len == 0 || b.len == 0 then true
  else if a.seg == b.seg then
    decide (a.off + a.len ≤ b.off) || decide (b.off + b.len ≤ a.off)
  else true

def inBounds (m : Mem) (sp : ByteSpan) : Bool :=
  decide (sp.off + sp.len ≤ (byteList (getSeg m sp.seg)).length)

@[inline] def inBoundsBytes (m : Mem) (sp : ByteSpan) : Bool :=
  decide (sp.off + sp.len ≤ segmentLength m sp.seg)

@[csimp] theorem inBounds_eq_bytes : @inBounds = @inBoundsBytes := rfl

theorem disjoint_symm (a b : ByteSpan) : a.disjoint b = b.disjoint a := by
  unfold disjoint
  by_cases ha : a.len = 0 <;> by_cases hb : b.len = 0
  · simp [ha, hb]
  · simp [ha]
  · simp [hb]
  · by_cases hs : a.seg = b.seg
    · have hs' : b.seg = a.seg := hs.symm
      have h1 : (a.len == 0 || b.len == 0) = false := by simp [ha, hb]
      have h2 : (b.len == 0 || a.len == 0) = false := by simp [ha, hb]
      have h3 : (a.seg == b.seg) = true := by simp [hs]
      have h4 : (b.seg == a.seg) = true := by simp [hs']
      rw [h1, h2, h3, h4]
      simp only [Bool.false_eq_true, ↓reduceIte]
      exact Bool.or_comm _ _
    · have hs' : b.seg ≠ a.seg := fun h => hs h.symm
      simp [ha, hb, hs, hs']

theorem disjoint_of_ne_seg {a b : ByteSpan} (h : a.seg ≠ b.seg) :
    a.disjoint b = true := by
  unfold disjoint
  by_cases ha : a.len = 0
  · simp [ha]
  · by_cases hb : b.len = 0
    · simp [hb]
    · simp [ha, hb, h]

theorem disjoint_of_range {a b : ByteSpan}
    (h : a.off + a.len ≤ b.off ∨ b.off + b.len ≤ a.off) :
    a.disjoint b = true := by
  unfold disjoint
  by_cases ha : a.len = 0
  · simp [ha]
  · by_cases hb : b.len = 0
    · simp [hb]
    · by_cases hs : a.seg = b.seg
      · rcases h with h1 | h2
        · simp [ha, hb, hs, h1]
        · simp [ha, hb, hs, h2]
      · simp [ha, hb, hs]

theorem disjoint_same_seg_iff {a b : ByteSpan} (hs : a.seg = b.seg) :
    a.disjoint b = true ↔
      a.len = 0 ∨ b.len = 0 ∨ a.off + a.len ≤ b.off ∨ b.off + b.len ≤ a.off := by
  unfold disjoint
  by_cases ha : a.len = 0
  · simp [ha]
  · by_cases hb : b.len = 0
    · simp [hb]
    · simp [ha, hb, hs]

end ByteSpan

/-- Read exactly `sp.len` bytes from `sp` if in-bounds. -/
def Mem.readSpan (m : Mem) (sp : ByteSpan) : Option (List UInt8) :=
  let cur := byteList (getSeg m sp.seg)
  if sp.off + sp.len ≤ cur.length then
    some ((cur.drop sp.off).take sp.len)
  else none

/-- Write `bs` (requiring `bs.length = sp.len`) into `sp` if in-bounds. -/
def Mem.writeSpan (m : Mem) (sp : ByteSpan) (bs : List UInt8) : Option Mem :=
  let cur := byteList (getSeg m sp.seg)
  if bs.length == sp.len && decide (sp.off + sp.len ≤ cur.length) then
    some (setSeg m sp.seg (ofBytesList (spliceSlice cur sp.off bs)))
  else none

/-- Executable span access copies just the requested bytes. The equalities
    below are checked by Lean before the compiler substitutes either path. -/
def Mem.readSpanBytes (m : Mem) (sp : ByteSpan) : Option (List UInt8) :=
  let cur := getSeg m sp.seg
  if sp.off + sp.len ≤ cur.size then
    some (byteList (cur.extract sp.off (sp.off + sp.len)))
  else none

@[csimp] theorem Mem.readSpan_eq_bytes : @Mem.readSpan = @Mem.readSpanBytes := by
  funext m sp
  simp [Mem.readSpan, Mem.readSpanBytes, byteList, ByteArray.data_extract, List.extract_eq_take_drop]
  rfl

-- Inline through Option.getD so the failure continuation does not keep
-- the original segment alive on the success path.
@[inline] def Mem.writeSpanBytes (m : Mem) (sp : ByteSpan) (bs : List UInt8) : Option Mem :=
  let cur := getSeg m sp.seg
  if bs.length == sp.len && decide (sp.off + sp.len ≤ cur.size) then
    -- Project the other segments before copying. The runtime can reuse a unique
    -- state array once the old Mem record no longer holds a reference to it.
    match sp.seg with
    | .state =>
      some ⟨(ofBytesList bs).copySlice 0 m.state sp.off bs.length,
            m.input, m.table, m.output, m.evalSeg, m.scratch⟩
    | .scratch =>
      some ⟨m.state, m.input, m.table, m.output, m.evalSeg,
            (ofBytesList bs).copySlice 0 m.scratch sp.off bs.length⟩
    | seg => some (setSeg m seg ((ofBytesList bs).copySlice 0 cur sp.off bs.length))
  else none

@[csimp] theorem Mem.writeSpan_eq_bytes : @Mem.writeSpan = @Mem.writeSpanBytes := by
  funext m sp bs
  have copy_eq (cur : ByteArray) :
      (ofBytesList bs).copySlice 0 cur sp.off bs.length =
        ofBytesList (spliceSlice (byteList cur) sp.off bs) := by
    apply ByteArray.ext
    apply Array.toList_inj.mp
    simp [ByteArray.copySlice, ofBytesList, spliceSlice, List.extract_eq_take_drop, byteList]
    apply List.take_of_length_le; simp
  cases sp with
  | mk seg off len =>
    cases seg <;> simp only [Mem.writeSpan, Mem.writeSpanBytes, copy_eq, byteList,
      Array.length_toList, ByteArray.size_data, getSeg, setSeg] <;> rfl

theorem writeSpan_preserves_seg_length {m m' : Mem} {sp : ByteSpan} {bs : List UInt8}
    (hw : m.writeSpan sp bs = some m') (s : Segment) :
    (byteList (getSeg m' s)).length = (byteList (getSeg m s)).length := by
  unfold Mem.writeSpan at hw
  dsimp only at hw
  split at hw
  · rename_i hc
    injection hw with hm; subst hm
    simp only [Bool.and_eq_true, beq_iff_eq, decide_eq_true_eq] at hc
    by_cases hs : sp.seg = s
    · subst hs
      rw [getSeg_setSeg_self, byteList_ofBytesList]
      exact spliceSlice_length _ _ _ (by omega)
    · rw [getSeg_setSeg_ne hs]
  · cases hw

theorem writeSpan_preserves_other_seg {m m' : Mem} {sp : ByteSpan} {bs : List UInt8}
    {s : Segment} (hne : sp.seg ≠ s) (hw : m.writeSpan sp bs = some m') :
    getSeg m' s = getSeg m s := by
  unfold Mem.writeSpan at hw
  dsimp only at hw
  split at hw
  · injection hw with hm; subst hm
    exact getSeg_setSeg_ne hne _
  · cases hw

theorem writeSpan_preserves_WFSz {sz : Segment → Nat} {m m' : Mem} {sp : ByteSpan}
    {bs : List UInt8} (hm : m.WFSz sz) (hw : m.writeSpan sp bs = some m') :
    m'.WFSz sz := by
  intro s
  rw [writeSpan_preserves_seg_length hw s]
  exact hm s

/-- **Frame Law 4 (`writeSpan_preserves_WFLayout`)**: every in-bounds `writeSpan`
    preserves `Mem.WFLayout L`. -/
@[simp] theorem writeSpan_preserves_WFLayout {L : MemoryLayout} {m m' : Mem} {sp : ByteSpan}
    {bs : List UInt8} (hm : m.WFLayout L) (hw : m.writeSpan sp bs = some m') :
    m'.WFLayout L :=
  writeSpan_preserves_WFSz hm hw

/-- **Frame Law 1 (`readSpan_writeSpan_same`)**: writing `bs` at `sp` and reading `sp`
    returns `some bs`. -/
@[simp] theorem readSpan_writeSpan_same {m m' : Mem} {sp : ByteSpan} {bs : List UInt8}
    (hw : m.writeSpan sp bs = some m') :
    m'.readSpan sp = some bs := by
  unfold Mem.writeSpan at hw
  dsimp only at hw
  split at hw
  · rename_i hc
    injection hw with hm; subst hm
    simp only [Bool.and_eq_true, beq_iff_eq, decide_eq_true_eq] at hc
    rcases hc with ⟨hlen, hle⟩
    unfold Mem.readSpan
    simp only [getSeg_setSeg_self, byteList_ofBytesList]
    have hspLen : (spliceSlice (byteList (getSeg m sp.seg)) sp.off bs).length =
        (byteList (getSeg m sp.seg)).length :=
      spliceSlice_length _ _ _ (by omega)
    rw [hspLen, ite_eq_left hle]
    congr 1
    unfold spliceSlice
    rw [hlen]
    exact list_drop_take_write_same (byteList (getSeg m sp.seg)) bs sp.off sp.len hlen hle
  · cases hw

/-- **Frame Law 2 (`readSpan_writeSpan_disjoint`)**: writing at `sp1` leaves
    `readSpan m sp2` unchanged whenever `sp1.disjoint sp2 = true`. -/
@[simp] theorem readSpan_writeSpan_disjoint {m m' : Mem} {sp1 sp2 : ByteSpan} {bs : List UInt8}
    (hw : m.writeSpan sp1 bs = some m') (hdisj : sp1.disjoint sp2 = true) :
    m'.readSpan sp2 = m.readSpan sp2 := by
  by_cases hseg : sp1.seg = sp2.seg
  · unfold Mem.writeSpan at hw
    dsimp only at hw
    split at hw
    · rename_i hc
      injection hw with hm; subst hm
      simp only [Bool.and_eq_true, beq_iff_eq, decide_eq_true_eq] at hc
      rcases hc with ⟨hlen, hle⟩
      have hd := (ByteSpan.disjoint_same_seg_iff hseg).mp hdisj
      unfold Mem.readSpan
      dsimp only
      rw [← hseg, getSeg_setSeg_self, byteList_ofBytesList]
      have hspLen : (spliceSlice (byteList (getSeg m sp1.seg)) sp1.off bs).length =
          (byteList (getSeg m sp1.seg)).length :=
        spliceSlice_length _ _ _ (by omega)
      rw [hspLen]
      split
      · congr 1
        unfold spliceSlice
        rw [hlen]
        exact list_drop_take_write_disj (byteList (getSeg m sp1.seg)) bs
          sp1.off sp1.len sp2.off sp2.len hlen hle hd
      · rfl
    · cases hw
  · have hother := writeSpan_preserves_other_seg hseg hw
    unfold Mem.readSpan
    rw [hother]

/-- **Frame Law 3 (`writeSpan_commute_disjoint`)**: writes to disjoint spans `sp1`
    and `sp2` commute identically on `Mem` (as `Option Mem`). -/
@[simp] theorem writeSpan_commute_disjoint (m : Mem) (sp1 sp2 : ByteSpan) (bs1 bs2 : List UInt8)
    (hdisj : sp1.disjoint sp2 = true) :
    (m.writeSpan sp1 bs1).bind (fun m1 => m1.writeSpan sp2 bs2) =
    (m.writeSpan sp2 bs2).bind (fun m2 => m2.writeSpan sp1 bs1) := by
  by_cases hseg : sp1.seg = sp2.seg
  · have hd := (ByteSpan.disjoint_same_seg_iff hseg).mp hdisj
    unfold Mem.writeSpan
    dsimp only
    by_cases hc1 : bs1.length = sp1.len ∧ sp1.off + sp1.len ≤ (byteList (getSeg m sp1.seg)).length
    · by_cases hc2 : bs2.length = sp2.len ∧ sp2.off + sp2.len ≤ (byteList (getSeg m sp2.seg)).length
      · have h1b : (bs1.length == sp1.len && decide (sp1.off + sp1.len ≤ (byteList (getSeg m sp1.seg)).length)) = true := by
          simp only [Bool.and_eq_true, beq_iff_eq, decide_eq_true_eq]; exact hc1
        have h2b : (bs2.length == sp2.len && decide (sp2.off + sp2.len ≤ (byteList (getSeg m sp2.seg)).length)) = true := by
          simp only [Bool.and_eq_true, beq_iff_eq, decide_eq_true_eq]; exact hc2
        rw [ite_eq_left h1b, ite_eq_left h2b]
        simp only [Option.bind_some, ← hseg, getSeg_setSeg_self, byteList_ofBytesList]
        have hl1 : (spliceSlice (byteList (getSeg m sp1.seg)) sp1.off bs1).length =
            (byteList (getSeg m sp1.seg)).length := spliceSlice_length _ _ _ (by omega)
        have hl2 : (spliceSlice (byteList (getSeg m sp1.seg)) sp2.off bs2).length =
            (byteList (getSeg m sp1.seg)).length := spliceSlice_length _ _ _ (by rw [hseg]; omega)
        have h2b' : (bs2.length == sp2.len && decide (sp2.off + sp2.len ≤ (spliceSlice (byteList (getSeg m sp1.seg)) sp1.off bs1).length)) = true := by
          rw [hl1, hseg]; exact h2b
        have h1b' : (bs1.length == sp1.len && decide (sp1.off + sp1.len ≤ (spliceSlice (byteList (getSeg m sp1.seg)) sp2.off bs2).length)) = true := by
          rw [hl2]; exact h1b
        rw [ite_eq_left h2b', ite_eq_left h1b']
        simp only [setSeg_setSeg_self, Option.some.injEq]
        congr 2
        exact list_write_commute_disj (byteList (getSeg m sp1.seg)) bs1 bs2 sp1.off sp2.off
          (by omega) (by rw [hseg]; omega) (by omega)
      · have h2f : ¬ (bs2.length == sp2.len && decide (sp2.off + sp2.len ≤ (byteList (getSeg m sp2.seg)).length)) = true := by
          simp only [Bool.and_eq_true, beq_iff_eq, decide_eq_true_eq]; exact hc2
        have h1b : (bs1.length == sp1.len && decide (sp1.off + sp1.len ≤ (byteList (getSeg m sp1.seg)).length)) = true := by
          simp only [Bool.and_eq_true, beq_iff_eq, decide_eq_true_eq]; exact hc1
        rw [ite_eq_left h1b, ite_eq_right h2f]
        simp only [Option.bind_some, Option.bind_none, ← hseg, getSeg_setSeg_self, byteList_ofBytesList]
        have hl1 : (spliceSlice (byteList (getSeg m sp1.seg)) sp1.off bs1).length =
            (byteList (getSeg m sp1.seg)).length := spliceSlice_length _ _ _ (by omega)
        rw [hl1, hseg, ite_eq_right h2f]
    · have h1f : ¬ (bs1.length == sp1.len && decide (sp1.off + sp1.len ≤ (byteList (getSeg m sp1.seg)).length)) = true := by
        simp only [Bool.and_eq_true, beq_iff_eq, decide_eq_true_eq]; exact hc1
      rw [ite_eq_right h1f]
      simp only [Option.bind_none]
      by_cases hc2 : bs2.length = sp2.len ∧ sp2.off + sp2.len ≤ (byteList (getSeg m sp2.seg)).length
      · have h2b : (bs2.length == sp2.len && decide (sp2.off + sp2.len ≤ (byteList (getSeg m sp2.seg)).length)) = true := by
          simp only [Bool.and_eq_true, beq_iff_eq, decide_eq_true_eq]; exact hc2
        rw [ite_eq_left h2b]
        simp only [Option.bind_some, hseg, getSeg_setSeg_self, byteList_ofBytesList]
        have hl2 : (spliceSlice (byteList (getSeg m sp2.seg)) sp2.off bs2).length =
            (byteList (getSeg m sp2.seg)).length := spliceSlice_length _ _ _ (by omega)
        rw [hl2, ← hseg, ite_eq_right h1f]
      · have h2f : ¬ (bs2.length == sp2.len && decide (sp2.off + sp2.len ≤ (byteList (getSeg m sp2.seg)).length)) = true := by
          simp only [Bool.and_eq_true, beq_iff_eq, decide_eq_true_eq]; exact hc2
        rw [ite_eq_right h2f]; rfl
  · unfold Mem.writeSpan
    dsimp only
    have hseg' : sp2.seg ≠ sp1.seg := fun h => hseg h.symm
    by_cases h1b : (bs1.length == sp1.len && decide (sp1.off + sp1.len ≤ (byteList (getSeg m sp1.seg)).length)) = true
    · by_cases h2b : (bs2.length == sp2.len && decide (sp2.off + sp2.len ≤ (byteList (getSeg m sp2.seg)).length)) = true
      · rw [ite_eq_left h1b, ite_eq_left h2b]
        simp only [Option.bind_some, getSeg_setSeg_ne hseg, getSeg_setSeg_ne hseg']
        rw [ite_eq_left h2b, ite_eq_left h1b]
        simp only [Option.some.injEq]
        exact setSeg_setSeg_comm hseg _ _
      · rw [ite_eq_left h1b, ite_eq_right h2b]
        simp only [Option.bind_some, Option.bind_none, getSeg_setSeg_ne hseg]
        rw [ite_eq_right h2b]
    · rw [ite_eq_right h1b]
      simp only [Option.bind_none]
      by_cases h2b : (bs2.length == sp2.len && decide (sp2.off + sp2.len ≤ (byteList (getSeg m sp2.seg)).length)) = true
      · rw [ite_eq_left h2b]
        simp only [Option.bind_some, getSeg_setSeg_ne hseg']
        rw [ite_eq_right h1b]
      · rw [ite_eq_right h2b]; rfl

theorem writeSpan_commute_disjoint_stateHash {m m12 m21 : Mem}
    {sp1 sp2 : ByteSpan} {bs1 bs2 : List UInt8}
    (hdisj : sp1.disjoint sp2 = true)
    (h12 : (m.writeSpan sp1 bs1).bind (fun m1 => m1.writeSpan sp2 bs2) = some m12)
    (h21 : (m.writeSpan sp2 bs2).bind (fun m2 => m2.writeSpan sp1 bs1) = some m21) :
    m12 = m21 ∧ stateHash m12 = stateHash m21 := by
  rw [writeSpan_commute_disjoint m sp1 sp2 bs1 bs2 hdisj] at h12
  rw [h21] at h12
  injection h12 with heq
  exact ⟨heq.symm, congrArg stateHash heq.symm⟩

/-! ## 4. Typed `MemLens (α : Type)` -/

/-- Typed byte-interval lens into one `Segment` with proved byte-length and round-trip laws. -/
structure MemLens (α : Type) where
  span : ByteSpan
  encode : α → List UInt8
  decode : List UInt8 → Option α
  len_ok : ∀ a, (encode a).length = span.len
  roundtrip : ∀ a, decode (encode a) = some a

namespace MemLens

def read {α : Type} (lens : MemLens α) (m : Mem) : Option α :=
  (m.readSpan lens.span).bind lens.decode

def write {α : Type} (lens : MemLens α) (m : Mem) (a : α) : Option Mem :=
  m.writeSpan lens.span (lens.encode a)

@[simp] theorem read_write_same {α : Type} (lens : MemLens α) {m m' : Mem} {a : α}
    (hw : lens.write m a = some m') :
    lens.read m' = some a := by
  unfold read
  rw [readSpan_writeSpan_same hw]
  exact lens.roundtrip a

@[simp] theorem read_write_disjoint {α β : Type} (l1 : MemLens α) (l2 : MemLens β)
    {m m' : Mem} {a : α}
    (hw : l1.write m a = some m') (hdisj : l1.span.disjoint l2.span = true) :
    l2.read m' = l2.read m := by
  unfold read
  rw [readSpan_writeSpan_disjoint hw hdisj]

@[simp] theorem write_preserves_WFLayout {α : Type} (lens : MemLens α)
    {L : MemoryLayout} {m m' : Mem} {a : α}
    (hm : m.WFLayout L) (hw : lens.write m a = some m') :
    m'.WFLayout L :=
  writeSpan_preserves_WFLayout hm hw

/-- Canonical little-endian `BitVec 32` lens at `(seg, off)`. -/
def u32Lens (seg : Segment) (off : Nat) : MemLens (BitVec 32) where
  span := { seg := seg, off := off, len := 4 }
  encode := fun v => encodeLEBytes 4 v.toNat
  decode := fun bs => if bs.length == 4 then some (BitVec.ofNat 32 (decodeLEBytes bs)) else none
  len_ok := fun v => encodeLEBytes_length 4 v.toNat
  roundtrip := fun v => by
    simp only [encodeLEBytes_length, beq_self_eq_true, ↓reduceIte, Option.some.injEq]
    rw [decodeLEBytes_encodeLEBytes]
    have hpow : (256 : Nat) ^ 4 = 2 ^ 32 := by decide
    rw [hpow, Nat.mod_eq_of_lt v.isLt, BitVec.ofNat_toNat, BitVec.setWidth_eq]

/-- Canonical little-endian `BitVec 64` lens at `(seg, off)`. -/
def u64Lens (seg : Segment) (off : Nat) : MemLens (BitVec 64) where
  span := { seg := seg, off := off, len := 8 }
  encode := fun v => encodeLEBytes 8 v.toNat
  decode := fun bs => if bs.length == 8 then some (BitVec.ofNat 64 (decodeLEBytes bs)) else none
  len_ok := fun v => encodeLEBytes_length 8 v.toNat
  roundtrip := fun v => by
    simp only [encodeLEBytes_length, beq_self_eq_true, ↓reduceIte, Option.some.injEq]
    rw [decodeLEBytes_encodeLEBytes]
    have hpow : (256 : Nat) ^ 8 = 2 ^ 64 := by decide
    rw [hpow, Nat.mod_eq_of_lt v.isLt, BitVec.ofNat_toNat, BitVec.setWidth_eq]

/-- Canonical little-endian `BitVec 16` lens at `(seg, off)`. -/
def u16Lens (seg : Segment) (off : Nat) : MemLens (BitVec 16) where
  span := { seg := seg, off := off, len := 2 }
  encode := fun v => encodeLEBytes 2 v.toNat
  decode := fun bs => if bs.length == 2 then some (BitVec.ofNat 16 (decodeLEBytes bs)) else none
  len_ok := fun v => encodeLEBytes_length 2 v.toNat
  roundtrip := fun v => by
    simp only [encodeLEBytes_length, beq_self_eq_true, ↓reduceIte, Option.some.injEq]
    rw [decodeLEBytes_encodeLEBytes]
    have hpow : (256 : Nat) ^ 2 = 2 ^ 16 := by decide
    rw [hpow, Nat.mod_eq_of_lt v.isLt, BitVec.ofNat_toNat, BitVec.setWidth_eq]

/-- Canonical 1-byte `BitVec 8` lens at `(seg, off)`. -/
def u8Lens (seg : Segment) (off : Nat) : MemLens (BitVec 8) where
  span := { seg := seg, off := off, len := 1 }
  encode := fun v => encodeLEBytes 1 v.toNat
  decode := fun bs => if bs.length == 1 then some (BitVec.ofNat 8 (decodeLEBytes bs)) else none
  len_ok := fun v => encodeLEBytes_length 1 v.toNat
  roundtrip := fun v => by
    simp only [encodeLEBytes_length, beq_self_eq_true, ↓reduceIte, Option.some.injEq]
    rw [decodeLEBytes_encodeLEBytes]
    have hpow : (256 : Nat) ^ 1 = 2 ^ 8 := by decide
    rw [hpow, Nat.mod_eq_of_lt v.isLt, BitVec.ofNat_toNat, BitVec.setWidth_eq]

end MemLens

end WrelaCore
