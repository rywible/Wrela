import WrelaIR.WordGraph

namespace WrelaIR.WordRegion
open WrelaCore WrelaLang

/- Executable semantics for scheduled ParIR. This evaluates registers and
   effects directly, without calling a source evaluator or a backend. -/
private abbrev Word := BitVec 32

def evalBinary (op : WordBin) (signed : Bool) (x y : Word) : Word :=
  let val := fun (w : Word) => if signed then w.toInt else (w.toNat : Int)
  match op with
  | .add => x + y
  | .sub => x - y
  | .mul => x * y
  | .udiv => x / (if y != 0 then y else 1)
  | .band => x &&& y
  | .bor => x ||| y
  | .bxor => x ^^^ y
  | .shl => x <<< (y.toNat % 32)
  | .shr => if signed then x.sshiftRight (y.toNat % 32) else x >>> (y.toNat % 32)
  | .eq => if x == y then 1 else 0
  | .ne => if x != y then 1 else 0
  | .lt => if val x < val y then 1 else 0
  | .le => if val x ≤ val y then 1 else 0
  | .gt => if val x > val y then 1 else 0
  | .ge => if val x ≥ val y then 1 else 0

/-- Unboxed `UInt32` implementation of every `WordBin` operator (zero `Nat`/`Int` boxing). -/
@[inline] def fastBinaryU32 (op : WordBin) (signed : Bool) (a b : UInt32) : UInt32 :=
  match op with
  | .add => a + b
  | .sub => a - b
  | .mul => a * b
  | .udiv => a / (if b != 0 then b else 1)
  | .band => a &&& b
  | .bor => a ||| b
  | .bxor => a ^^^ b
  | .shl => a <<< b
  | .shr => if signed then (a.toInt32 >>> (b % 32).toInt32).toUInt32 else a >>> b
  | .eq => if a == b then 1 else 0
  | .ne => if a != b then 1 else 0
  | .lt => if (if signed then a.toInt32 < b.toInt32 else a < b) then 1 else 0
  | .le => if (if signed then a.toInt32 ≤ b.toInt32 else a ≤ b) then 1 else 0
  | .gt => if (if signed then b.toInt32 < a.toInt32 else b < a) then 1 else 0
  | .ge => if (if signed then b.toInt32 ≤ a.toInt32 else b ≤ a) then 1 else 0

/-- Native arithmetic for the executable interpreter. Mask the unsigned
    count before signed conversion so even a high-bit count stays in range. -/
def fastBinary (op : WordBin) (signed : Bool) (x y : BitVec 32) : BitVec 32 :=
  (fastBinaryU32 op signed (UInt32.ofBitVec x) (UInt32.ofBitVec y)).toBitVec

theorem fastBinaryU32_toBitVec (op : WordBin) (signed : Bool) (x y : BitVec 32) :
    (fastBinaryU32 op signed (UInt32.ofBitVec x) (UInt32.ofBitVec y)).toBitVec =
      evalBinary op signed x y := by
  cases op with
  | add | sub | mul | band | bor | bxor | shl => rfl
  | shr =>
    cases signed
    · rfl
    · simp only [fastBinaryU32, evalBinary, ↓reduceIte]
      change ((UInt32.ofBitVec x).toInt32 >>> ((UInt32.ofBitVec y) % 32).toInt32).toBitVec = _
      simp only [Int32.toBitVec_shiftRight]
      have h : (y % 32#32).msb = false := by simp [BitVec.msb_eq_decide]; omega
      simp [BitVec.smod_eq, h, show (32#32).msb = false from rfl]
  | udiv =>
    simp only [fastBinaryU32, evalBinary]
    by_cases hy : y = 0#32
    · subst hy; rfl
    · have h1 : (UInt32.ofBitVec y != 0) = true := by
        simp only [bne_iff_ne, ne_eq]; intro h; exact hy (congrArg UInt32.toBitVec h)
      have h2 : (y != 0#32) = true := by simpa using hy
      simp [h1, h2]
  | eq =>
    simp only [fastBinaryU32, evalBinary]
    by_cases h : x = y
    · subst h; simp
    · have h1 : (UInt32.ofBitVec x == UInt32.ofBitVec y) = false := by
        simp only [beq_eq_false_iff_ne, ne_eq]; intro he; exact h (congrArg UInt32.toBitVec he)
      simp [h1, h]
  | ne =>
    simp only [fastBinaryU32, evalBinary]
    by_cases h : x = y
    · subst h; simp
    · have h1 : (UInt32.ofBitVec x != UInt32.ofBitVec y) = true := by
        simp only [bne_iff_ne, ne_eq]; intro he; exact h (congrArg UInt32.toBitVec he)
      simp [h1, h]
  | lt =>
    cases signed
    · simp only [fastBinaryU32, evalBinary, UInt32.lt_iff_toNat_lt, UInt32.toNat_ofBitVec,
                 Bool.false_eq_true, ↓reduceIte, Int.ofNat_lt]
      split <;> rfl
    · simp only [fastBinaryU32, evalBinary, Int32.lt_iff_toInt_lt, Int32.toInt, ↓reduceIte]
      change (if x.toInt < y.toInt then (1 : UInt32) else 0).toBitVec = _
      split <;> rfl
  | le =>
    cases signed
    · simp only [fastBinaryU32, evalBinary, UInt32.le_iff_toNat_le, UInt32.toNat_ofBitVec,
                 Bool.false_eq_true, ↓reduceIte, Int.ofNat_le]
      split <;> rfl
    · simp only [fastBinaryU32, evalBinary, Int32.le_iff_toInt_le, Int32.toInt, ↓reduceIte]
      change (if x.toInt ≤ y.toInt then (1 : UInt32) else 0).toBitVec = _
      split <;> rfl
  | gt =>
    cases signed
    · simp only [fastBinaryU32, evalBinary, UInt32.lt_iff_toNat_lt, UInt32.toNat_ofBitVec,
                 Bool.false_eq_true, ↓reduceIte, gt_iff_lt, Int.ofNat_lt]
      split <;> rfl
    · simp only [fastBinaryU32, evalBinary, Int32.lt_iff_toInt_lt, Int32.toInt, ↓reduceIte, gt_iff_lt]
      change (if y.toInt < x.toInt then (1 : UInt32) else 0).toBitVec = _
      split <;> rfl
  | ge =>
    cases signed
    · simp only [fastBinaryU32, evalBinary, UInt32.le_iff_toNat_le, UInt32.toNat_ofBitVec,
                 Bool.false_eq_true, ↓reduceIte, ge_iff_le, Int.ofNat_le]
      split <;> rfl
    · simp only [fastBinaryU32, evalBinary, Int32.le_iff_toInt_le, Int32.toInt, ↓reduceIte, ge_iff_le]
      change (if y.toInt ≤ x.toInt then (1 : UInt32) else 0).toBitVec = _
      split <;> rfl

@[csimp] theorem fastBinary_eq : evalBinary = fastBinary := by
  funext op signed x y
  exact (fastBinaryU32_toBitVec op signed x y).symm

/-- Direct zero-allocation little-endian `UInt32` read from a `ByteArray`. -/
@[inline] def readU32Bytes (cur : ByteArray) (off : Nat) : Option UInt32 :=
  if h : off + 4 ≤ cur.size then
    let b0 := (cur.get off (by omega)).toUInt32
    let b1 := (cur.get (off + 1) (by omega)).toUInt32
    let b2 := (cur.get (off + 2) (by omega)).toUInt32
    let b3 := (cur.get (off + 3) (by omega)).toUInt32
    some (b0 ||| (b1 <<< 8) ||| (b2 <<< 16) ||| (b3 <<< 24))
  else none

private theorem ba_size_set (cur : ByteArray) (i : Nat) (b : UInt8) (h : i < cur.size) :
    (cur.set i b h).size = cur.size := by
  simp only [ByteArray.size, ByteArray.set, Array.size_set]

/-- Direct in-place little-endian `UInt32` write into a `ByteArray` when uniquely owned. -/
@[inline] def writeU32Bytes (cur : ByteArray) (off : Nat) (v : UInt32) : Option ByteArray :=
  if h : off + 4 ≤ cur.size then
    let a0 := cur.set off v.toUInt8 (by omega)
    let a1 := a0.set (off + 1) (v >>> 8).toUInt8 (by simp only [a0, ba_size_set]; omega)
    let a2 := a1.set (off + 2) (v >>> 16).toUInt8 (by simp only [a1, a0, ba_size_set]; omega)
    some (a2.set (off + 3) (v >>> 24).toUInt8 (by simp only [a2, a1, a0, ba_size_set]; omega))
  else none

@[inline] def readU32Seg (seg : Segment) (off : Nat) (m : Mem) : Option UInt32 :=
  match seg with
  | .state => readU32Bytes m.state off
  | .scratch => readU32Bytes m.scratch off
  | .input => readU32Bytes m.input off
  | .output => readU32Bytes m.output off
  | .table => readU32Bytes m.table off
  | .evalSeg => readU32Bytes m.evalSeg off

@[inline] def writeU32Seg (seg : Segment) (off : Nat) (m : Mem) (v : UInt32) : Option Mem :=
  match seg with
  | .state =>
    match writeU32Bytes m.state off v with
    | some st => some ⟨st, m.input, m.table, m.output, m.evalSeg, m.scratch⟩
    | none => none
  | .scratch =>
    match writeU32Bytes m.scratch off v with
    | some sc => some ⟨m.state, m.input, m.table, m.output, m.evalSeg, sc⟩
    | none => none
  | .input =>
    match writeU32Bytes m.input off v with
    | some inp => some ⟨m.state, inp, m.table, m.output, m.evalSeg, m.scratch⟩
    | none => none
  | .output =>
    match writeU32Bytes m.output off v with
    | some out => some ⟨m.state, m.input, m.table, out, m.evalSeg, m.scratch⟩
    | none => none
  | .table =>
    match writeU32Bytes m.table off v with
    | some tbl => some ⟨m.state, m.input, tbl, m.output, m.evalSeg, m.scratch⟩
    | none => none
  | .evalSeg =>
    match writeU32Bytes m.evalSeg off v with
    | some ev => some ⟨m.state, m.input, m.table, m.output, ev, m.scratch⟩
    | none => none

private theorem pack4_toNat (x0 x1 x2 x3 : UInt8) :
    (x0.toUInt32 ||| (x1.toUInt32 <<< 8) ||| (x2.toUInt32 <<< 16) ||| (x3.toUInt32 <<< 24)).toNat =
      x0.toNat + 256 * (x1.toNat + 256 * (x2.toNat + 256 * (x3.toNat + 256 * 0))) := by
  have h0 : x0.toNat < 256 := x0.toBitVec.isLt
  have h1 : x1.toNat < 256 := x1.toBitVec.isLt
  have h2 : x2.toNat < 256 := x2.toBitVec.isLt
  have h3 : x3.toNat < 256 := x3.toBitVec.isLt
  have hb : ∀ (a b k : Nat), a < 2 ^ k → a ||| (b <<< k) = a + b * 2 ^ k := by
    intro a b k ha
    apply Nat.eq_of_testBit_eq
    intro i
    rw [Nat.testBit_or, Nat.testBit_shiftLeft]
    by_cases hi : i < k
    · have hge : ¬(i ≥ k) := by omega
      simp only [hge, decide_false, Bool.false_and, Bool.or_false]
      simp only [Nat.testBit, Nat.shiftRight_eq_div_pow]
      have hk : 2 ^ k = 2 ^ i * 2 ^ (k - i) := by rw [← Nat.pow_add, Nat.add_sub_cancel' (by omega)]
      have hdiv : (a + b * 2 ^ k) / 2 ^ i = a / 2 ^ i + b * 2 ^ (k - i) := by
        rw [hk, ← Nat.mul_assoc, Nat.mul_comm b (2 ^ i), Nat.mul_assoc,
            Nat.add_mul_div_left _ _ (Nat.two_pow_pos i)]
      have heven : (b * 2 ^ (k - i)) % 2 = 0 := by
        have h2 : 2 ^ (k - i) = 2 * 2 ^ (k - i - 1) := by
          rw [← Nat.pow_succ']; exact congrArg (2 ^ ·) (by omega)
        rw [h2, ← Nat.mul_assoc, Nat.mul_comm b 2, Nat.mul_assoc, Nat.mul_mod_right]
      rw [hdiv]
      have hmod : (a / 2 ^ i + b * 2 ^ (k - i)) % 2 = (a / 2 ^ i) % 2 := by omega
      simp [hmod]
    · have hge : i ≥ k := by omega
      have hta : a.testBit i = false :=
        Nat.testBit_lt_two_pow (Nat.lt_of_lt_of_le ha (Nat.pow_le_pow_right (by omega) hge))
      simp only [hge, decide_true, Bool.true_and, hta, Bool.false_or]
      simp only [Nat.testBit, Nat.shiftRight_eq_div_pow]
      have hi_eq : 2 ^ i = 2 ^ k * 2 ^ (i - k) := by rw [← Nat.pow_add, Nat.add_sub_cancel' hge]
      rw [hi_eq, ← Nat.div_div_eq_div_mul, Nat.add_mul_div_right _ _ (Nat.two_pow_pos k),
          Nat.div_eq_of_lt ha, Nat.zero_add]
  simp only [UInt32.toNat_or, UInt32.toNat_shiftLeft, UInt8.toNat_toUInt32]
  have hm8 : (8 : UInt32).toNat % 32 = 8 := rfl
  have hm16 : (16 : UInt32).toNat % 32 = 16 := rfl
  have hm24 : (24 : UInt32).toNat % 32 = 24 := rfl
  rw [hm8, hm16, hm24]
  have hs1 : (x1.toNat <<< 8) % 2^32 = x1.toNat <<< 8 := by rw [Nat.shiftLeft_eq]; exact Nat.mod_eq_of_lt (by omega)
  have hs2 : (x2.toNat <<< 16) % 2^32 = x2.toNat <<< 16 := by rw [Nat.shiftLeft_eq]; exact Nat.mod_eq_of_lt (by omega)
  have hs3 : (x3.toNat <<< 24) % 2^32 = x3.toNat <<< 24 := by rw [Nat.shiftLeft_eq]; exact Nat.mod_eq_of_lt (by omega)
  rw [hs1, hs2, hs3]
  rw [hb x0.toNat x1.toNat 8 (by omega)]
  rw [hb (x0.toNat + x1.toNat * 2 ^ 8) x2.toNat 16 (by omega)]
  rw [hb (x0.toNat + x1.toNat * 2 ^ 8 + x2.toNat * 2 ^ 16) x3.toNat 24 (by omega)]
  omega

private theorem readU32Bytes_eq (cur : ByteArray) (off : Nat) :
    (readU32Bytes cur off).map UInt32.toBitVec =
      (if off + 4 ≤ (byteList cur).length then
        some (((byteList cur).drop off).take 4)
       else none).bind (fun bs => if bs.length == 4 then some (BitVec.ofNat 32 (decodeLEBytes bs)) else none) := by
  unfold readU32Bytes
  have hlen : (byteList cur).length = cur.size := by simp [byteList]
  rw [hlen]
  split
  · rename_i h
    simp only [Option.bind_some, Option.map_some]
    have hdrop : ((byteList cur).drop off).take 4 =
        [cur.get off (by omega), cur.get (off + 1) (by omega),
         cur.get (off + 2) (by omega), cur.get (off + 3) (by omega)] := by
      apply List.ext_getElem
      · rw [List.length_take, List.length_drop, byteList, Array.length_toList]
        change min 4 (cur.size - off) = 4
        omega
      · intro i hi1 hi2
        have hi : i < 4 := by simpa using hi2
        have hget : (((byteList cur).drop off).take 4)[i] =
            cur.data[off + i]'(by change off + i < cur.size; omega) := by
          simp only [List.getElem_take, List.getElem_drop, byteList, Array.getElem_toList]
        rw [hget]
        rcases i with _ | _ | _ | _ | i
        · rfl
        · rfl
        · rfl
        · rfl
        · omega
    rw [hdrop]
    simp only [List.length_cons, List.length_nil, beq_self_eq_true, ↓reduceIte, Option.some.injEq]
    apply BitVec.eq_of_toNat_eq
    have hb0 : (cur.get off (by omega)).toNat < 256 := (cur.get off (by omega)).toBitVec.isLt
    have hb1 : (cur.get (off + 1) (by omega)).toNat < 256 := (cur.get (off + 1) (by omega)).toBitVec.isLt
    have hb2 : (cur.get (off + 2) (by omega)).toNat < 256 := (cur.get (off + 2) (by omega)).toBitVec.isLt
    have hb3 : (cur.get (off + 3) (by omega)).toNat < 256 := (cur.get (off + 3) (by omega)).toBitVec.isLt
    simp only [UInt32.toNat_toBitVec, BitVec.toNat_ofNat, decodeLEBytes]
    rw [pack4_toNat]
    exact (Nat.mod_eq_of_lt (by omega)).symm
  · rfl

theorem readU32Seg_eq (seg : Segment) (off : Nat) (m : Mem) :
    (readU32Seg seg off m).map UInt32.toBitVec = (MemLens.u32Lens seg off).read m := by
  cases seg
  · exact readU32Bytes_eq m.state off
  · exact readU32Bytes_eq m.input off
  · exact readU32Bytes_eq m.table off
  · exact readU32Bytes_eq m.output off
  · exact readU32Bytes_eq m.evalSeg off
  · exact readU32Bytes_eq m.scratch off

private theorem set4_eq_splice (xs : List UInt8) (off : Nat) (b0 b1 b2 b3 : UInt8)
    (h : off + 4 ≤ xs.length) :
    (((xs.set off b0).set (off + 1) b1).set (off + 2) b2).set (off + 3) b3 =
      spliceSlice xs off [b0, b1, b2, b3] := by
  have htake : (xs.take off).length = off := by rw [List.length_take]; omega
  apply List.ext_getElem
  · simp [spliceSlice, htake]; omega
  · intro i hi1 hi2
    have hi : i < xs.length := by simpa using hi1
    simp only [spliceSlice]
    by_cases h0 : i = off
    · subst h0
      rw [List.getElem_set_ne (by omega), List.getElem_set_ne (by omega),
          List.getElem_set_ne (by omega), List.getElem_set_self]
      rw [List.getElem_append_left (by simp [htake]), List.getElem_append_right (by omega)]
      simp [htake]
    · by_cases h1 : i = off + 1
      · subst h1
        rw [List.getElem_set_ne (by omega), List.getElem_set_ne (by omega),
            List.getElem_set_self]
        rw [List.getElem_append_left (by simp [htake]), List.getElem_append_right (by omega)]
        simp [htake]
      · by_cases h2 : i = off + 2
        · subst h2
          rw [List.getElem_set_ne (by omega), List.getElem_set_self]
          rw [List.getElem_append_left (by simp [htake]), List.getElem_append_right (by omega)]
          simp [htake]
        · by_cases h3 : i = off + 3
          · subst h3
            rw [List.getElem_set_self]
            rw [List.getElem_append_left (by simp [htake]), List.getElem_append_right (by omega)]
            simp [htake]
          · rw [List.getElem_set_ne (by omega), List.getElem_set_ne (by omega),
                List.getElem_set_ne (by omega), List.getElem_set_ne (by omega)]
            by_cases hlt : i < off
            · rw [List.getElem_append_left (by simp [htake]; omega),
                  List.getElem_append_left (by omega), List.getElem_take]
            · rw [List.getElem_append_right (by simp [htake]; omega), List.getElem_drop]
              congr 1; simp [htake]; omega

private theorem writeU32Bytes_eq (cur : ByteArray) (off : Nat) (v : UInt32) :
    writeU32Bytes cur off v =
      if off + 4 ≤ (byteList cur).length then
        some (ofBytesList (spliceSlice (byteList cur) off (encodeLEBytes 4 v.toNat)))
      else none := by
  unfold writeU32Bytes
  have hlen : (byteList cur).length = cur.size := by simp [byteList]
  rw [hlen]
  split
  · rename_i h
    dsimp only
    congr 1
    apply ByteArray.ext
    apply Array.toList_inj.mp
    have hbytes : encodeLEBytes 4 v.toNat =
        [v.toUInt8, (v >>> 8).toUInt8, (v >>> 16).toUInt8, (v >>> 24).toUInt8] := by
      simp only [encodeLEBytes]
      refine List.cons.injEq .. |>.mpr ⟨?_, List.cons.injEq .. |>.mpr ⟨?_, List.cons.injEq .. |>.mpr ⟨?_, List.cons.injEq .. |>.mpr ⟨?_, rfl⟩⟩⟩⟩
      · apply UInt8.eq_of_toBitVec_eq; apply BitVec.eq_of_toNat_eq; simp
      · apply UInt8.eq_of_toBitVec_eq; apply BitVec.eq_of_toNat_eq
        simp [Nat.shiftRight_eq_div_pow]
      · apply UInt8.eq_of_toBitVec_eq; apply BitVec.eq_of_toNat_eq
        simp [Nat.shiftRight_eq_div_pow]; omega
      · apply UInt8.eq_of_toBitVec_eq; apply BitVec.eq_of_toNat_eq
        simp [Nat.shiftRight_eq_div_pow]; omega
    rw [hbytes]
    simp only [ofBytesList, ByteArray.set, Array.toList_set]
    exact set4_eq_splice (byteList cur) off _ _ _ _ (by rw [hlen]; exact h)
  · rfl

theorem writeU32Seg_eq (seg : Segment) (off : Nat) (m : Mem) (v : UInt32) :
    writeU32Seg seg off m v = (MemLens.u32Lens seg off).write m v.toBitVec := by
  cases seg <;>
    simp only [writeU32Seg, MemLens.write, MemLens.u32Lens, Mem.writeSpan, getSeg, setSeg,
      encodeLEBytes_length, beq_self_eq_true, Bool.true_and, UInt32.toNat_toBitVec, writeU32Bytes_eq]
  · by_cases h : off + 4 ≤ (byteList m.state).length <;> simp [h]
  · by_cases h : off + 4 ≤ (byteList m.input).length <;> simp [h]
  · by_cases h : off + 4 ≤ (byteList m.table).length <;> simp [h]
  · by_cases h : off + 4 ≤ (byteList m.output).length <;> simp [h]
  · by_cases h : off + 4 ≤ (byteList m.evalSeg).length <;> simp [h]
  · by_cases h : off + 4 ≤ (byteList m.scratch).length <;> simp [h]

private structure FrameU32 where
  mem : Mem
  regs : Array UInt32

private def blockU32 (r : WordRegion) (ops : Array WordOp) (divPows : Array Nat)
    (lane offsetIndex : Nat) : Nat → Nat → Nat → FrameU32 → Option FrameU32
  | 0, _, _, _ => none
  | depth+1, lo, hi, frame => do
    let mut regs := frame.regs
    let mut m := frame.mem
    let mut cursor := lo
    let loadSeg : Segment := if r.copyBack then .scratch else .state
    let lane4 := 4 * lane
    for pc in [lo:hi] do
      if pc < cursor then continue
      let op ← ops[pc]?
      let value : UInt32 ← match op with
        | .carry start count stop => do
          guard (ops[pc+1]? == some .ordinal)
          let endPc := ops.findIdx fun | .finish j _ => j == pc | _ => false
          guard (endPc < hi)
          let some (.finish _ next) := ops[endPc]? | none
          let mut acc ← regs[start]?
          for k in [:count] do
            if stop && acc.toInt32 < 0 then break
            regs := (regs.set! pc acc).set! (pc+1) k.toUInt32
            let res ← blockU32 r ops divPows lane offsetIndex depth (pc+2) endPc ⟨m,regs⟩
            m := res.mem
            regs := res.regs
            if let some (j,off,i,v) := r.effect.stream then
              if j == pc then
                let idx ← regs[i]?
                let val ← regs[v]?
                m ← writeU32Seg .state (off + 4 * idx.toNat) m val
            acc ← regs[next]?
          regs := regs.set! endPc acc
          cursor := endPc+1
          pure acc
        | .ordinal | .finish .. => none
        | .literal n => pure n.toUInt32
        | .lane => pure lane.toUInt32
        | .axis d =>
          let pw := if h : d < divPows.size then divPows[d] else r.width ^ d
          pure ((offsetIndex / pw) % r.width).toUInt32
        | .port a i =>
          let idx ← regs[i]?
          readU32Seg (if a.input then .input else .output) (a.off + 4 * idx.toNat) m
        | .load off => readU32Seg loadSeg (off + lane4) m
        | .gather off i =>
          let idx ← regs[i]?
          readU32Seg .state (off + 4 * idx.toNat) m
        | .binary k s i j =>
          let a ← regs[i]?
          let b ← regs[j]?
          pure (fastBinaryU32 k s a b)
        | .choose c i j =>
          let cond ← regs[c]?
          regs[if cond != 0 then i else j]?
      regs := regs.set! pc value
    return ⟨m,regs⟩

/-- Evaluate a pre-filtered list of straight-line `(pc, WordOp)` pairs directly into `regs`.
    Reads only `m` (never mutates memory) and uses unboxed `UInt32` arithmetic. -/
@[inline] private def evalPureOps (ops : Array (Nat × WordOp)) (divPows : Array Nat)
    (width : Nat) (loadSeg : Segment) (m : Mem) (lane offsetIndex : Nat)
    (regs0 : Array UInt32) : Option (Array UInt32) := Id.run do
  let mut regs := regs0
  let lane4 := 4 * lane
  for (pc, op) in ops do
    let value : UInt32 ← match op with
      | .literal n => pure n.toUInt32
      | .lane => pure lane.toUInt32
      | .axis d =>
        let pw := if h : d < divPows.size then divPows[d] else width ^ d
        pure ((offsetIndex / pw) % width).toUInt32
      | .port a i =>
        let some idx := regs[i]? | return none
        let some v := readU32Seg (if a.input then .input else .output) (a.off + 4 * idx.toNat) m | return none
        pure v
      | .load off =>
        let some v := readU32Seg loadSeg (off + lane4) m | return none
        pure v
      | .gather off i =>
        let some idx := regs[i]? | return none
        let some v := readU32Seg .state (off + 4 * idx.toNat) m | return none
        pure v
      | .binary k s i j =>
        let some a := regs[i]? | return none
        let some b := regs[j]? | return none
        pure (fastBinaryU32 k s a b)
      | .choose c i j =>
        let some cond := regs[c]? | return none
        let some v := regs[if cond != 0 then i else j]? | return none
        pure v
      | .carry .. | .ordinal | .finish .. => return none
    regs := regs.set! pc value
  return some regs

/-- Classify whether a region's ops are straight-line SSA (`ref < pc`) so
    axis-independent ops can be hoisted out of the `offsetIndex` loop. -/
private def splitAxisOps (ops : Array WordOp) : Option (Array (Nat × WordOp) × Array (Nat × WordOp)) := Id.run do
  let mut dep := Array.replicate ops.size false
  let mut lanePcs : Array (Nat × WordOp) := #[]
  let mut axisPcs : Array (Nat × WordOp) := #[]
  for pc in [:ops.size] do
    let some op := ops[pc]? | return none
    let isDep : Bool ← match op with
      | .literal _ | .lane | .load _ => pure false
      | .axis _ => pure true
      | .port _ i | .gather _ i =>
        if i < pc then pure dep[i]! else return none
      | .binary _ _ i j =>
        if i < pc && j < pc then pure (dep[i]! || dep[j]!) else return none
      | .choose c i j =>
        if c < pc && i < pc && j < pc then pure (dep[c]! || dep[i]! || dep[j]!) else return none
      | .carry .. | .ordinal | .finish .. => return none
    dep := dep.set! pc isDep
    if isDep then axisPcs := axisPcs.push (pc, op)
    else lanePcs := lanePcs.push (pc, op)
  return some (lanePcs, axisPcs)

def execute (r : WordRegion) (before : Mem) : Option Mem := do
  let mut m := before
  let ops := r.ops.toArray
  let mut regs := Array.replicate ops.size (0 : UInt32)
  let divPows := Array.ofFn (n := r.axes + 1) fun d => r.width ^ d.1
  let loadSeg : Segment := if r.copyBack then .scratch else .state
  if r.axes != 0 then
    let totalOffsets := r.width ^ r.axes
    let writesArr := r.writes.toArray
    let mut sums := Array.replicate writesArr.size (0 : UInt32)
    match splitAxisOps ops with
    | some (lanePcs, axisPcs) =>
      for lane in [:r.card] do
        let lane4 := 4 * lane
        for k in [:writesArr.size] do
          let (off, _) := writesArr[k]!
          let v ← readU32Seg .state (off + lane4) m
          sums := sums.set! k v
        regs ← evalPureOps lanePcs divPows r.width loadSeg m lane 0 regs
        for offsetIndex in [:totalOffsets] do
          regs ← evalPureOps axisPcs divPows r.width loadSeg m lane offsetIndex regs
          for k in [:writesArr.size] do
            let (_, i) := writesArr[k]!
            let delta ← regs[i]?
            sums := sums.set! k (sums[k]! + delta)
        for k in [:writesArr.size] do
          let (off, _) := writesArr[k]!
          m ← writeU32Seg .scratch (off + lane4) m sums[k]!
    | none =>
      for lane in [:r.card] do
        let lane4 := 4 * lane
        for k in [:writesArr.size] do
          let (off, _) := writesArr[k]!
          let v ← readU32Seg .state (off + lane4) m
          sums := sums.set! k v
        for offsetIndex in [:totalOffsets] do
          let res ← blockU32 r ops divPows lane offsetIndex (ops.size+1) 0 ops.size ⟨m,regs⟩
          regs := res.regs
          for k in [:writesArr.size] do
            let (_, i) := writesArr[k]!
            let delta ← regs[i]?
            sums := sums.set! k (sums[k]! + delta)
        for k in [:writesArr.size] do
          let (off, _) := writesArr[k]!
          m ← writeU32Seg .scratch (off + lane4) m sums[k]!
  else
    let writesArr := r.writes.toArray
    let portsArr := r.effect.ports.toArray
    let storesArr := r.effect.stores.toArray
    for lane in [:r.card] do
      let res ← blockU32 r ops divPows lane 0 (ops.size+1) 0 ops.size ⟨m,regs⟩
      m := res.mem
      regs := res.regs
      if let some i := r.effect.guardReg then
        if (← regs[i]?) == 0 then continue
      let lane4 := 4 * lane
      for (off, i) in writesArr do
        m ← writeU32Seg .state (off + lane4) m (← regs[i]?)
      for (a, i, v) in portsArr do
        let idx ← regs[i]?
        m ← writeU32Seg (if a.input then .input else .output) (a.off + 4 * idx.toNat) m (← regs[v]?)
      for (off, i, v) in storesArr do
        let idx ← regs[i]?
        m ← writeU32Seg .state (off + 4 * idx.toNat) m (← regs[v]?)
  return m

def executeSchedule (rs : List WordRegion) (before : Mem) : Except String Mem := do
  let some tick := tickLens.read before | throw "Missing tick"
  let mut m := before
  for r in rs do
    if r.fires tick.toNat then
      let some next := execute r m | throw s!"Invalid register or address in {r.name} at byte {r.span.byteStart}"
      m := next
  let some result := tickLens.write m (tick + 1) | throw "Cannot commit tick"
  return result

end WrelaIR.WordRegion

namespace WrelaIR
open WrelaCore

/-- Shared evaluator sites are visible even when all comparison bytes match. -/
def referenceKernels : Nat → ParStmt → List String
  | 0, _ => ["<depth limit>"]
  | _, .seqKernel sk => [sk.ownerName]
  | n+1, .clockGate _ body => body.flatMap (referenceKernels n)
  | n+1, .parSpeculate x _ y _ => referenceKernels n x ++ referenceKernels n y
  | _, _ => []

/-- The direct executor takes either a complete list of lowered regions
    or a non-delegating gate program. No source program is available to
    the region interpreter, even on an error path. -/
inductive ScheduledPar where
  | words (first : WordRegion) (rest : List WordRegion)
  | gates (program : ParProg) (noDelegation : program.stmts.flatMap (referenceKernels 8) = [])

def ScheduledPar.step : ScheduledPar → Mem → Except String Mem
  | .words first rest, before => WordRegion.executeSchedule (first :: rest) before
  | .gates program _, before => do
    let some (next,_) := evalParIR program before | throw "Gate evaluation failed"
    return next

def ScheduledPar.references : ScheduledPar → List String
  | .words .. => []
  | .gates program _ => program.stmts.flatMap (referenceKernels 8)

theorem ScheduledPar.no_shared_kernel (s : ScheduledPar) : s.references = [] := by
  cases s with
  | words => rfl
  | gates _ h => exact h

end WrelaIR
