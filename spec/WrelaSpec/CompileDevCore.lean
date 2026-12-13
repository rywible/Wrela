/-
  WrelaSpec.CompileDevCore — foundational memory correspondence,
  structured-control `matchTables` invariants, multi-step `stepN`
  combinators, and scalar/SIMD semantic equivalence lemmas shared by
  `CompileDev.lean`.
-/
import WrelaSpec.WasmEncode
import WrelaSpec.MemoryLayout

namespace WrelaSpec

/-! ## 1. Segment-to-flat-memory correspondence -/

/-- Canonical flat linear-memory base address for each segment, matching
    the frozen sizes in `Memory.lean` (1024, 1024, 4096, 1024, 256, 256). -/
def segBase : Segment → Nat
  | .state => 0
  | .input => 1024
  | .table => 2048
  | .output => 6144
  | .evalSeg => 7168
  | .scratch => 7424

theorem segBase_add_segSize_le (s : Segment) :
    segBase s + segSize s ≤ 7680 := by
  cases s <;> decide

/-- Flat 7,680-byte concatenation of the six segments in canonical order. -/
def flatMem (m : Mem) : List UInt8 :=
  byteList m.state ++ byteList m.input ++ byteList m.table ++
  byteList m.output ++ byteList m.evalSeg ++ byteList m.scratch

/-- Full 1-page (65,536-byte) Wasm linear memory corresponding to `m`. -/
def wasmMemOf (m : Mem) : List UInt8 :=
  flatMem m ++ List.replicate (65536 - 7680) 0

theorem flatMem_length (m : Mem) (hwf : m.WF) :
    (flatMem m).length = 7680 := by
  have h1 := hwf .state
  have h2 := hwf .input
  have h3 := hwf .table
  have h4 := hwf .output
  have h5 := hwf .evalSeg
  have h6 := hwf .scratch
  unfold flatMem
  simp only [List.length_append, getSeg, segSize] at h1 h2 h3 h4 h5 h6 ⊢
  omega

theorem wasmMemOf_length (m : Mem) (hwf : m.WF) :
    (wasmMemOf m).length = 65536 := by
  unfold wasmMemOf
  rw [List.length_append, flatMem_length m hwf, List.length_replicate]

theorem drop_append_ge {α : Type} (a b : List α) (n : Nat) (h : a.length ≤ n) :
    (a ++ b).drop n = b.drop (n - a.length) := by
  rw [List.drop_append, List.drop_eq_nil_of_le h, List.nil_append]

theorem flatMem_seg_slice (m : Mem) (hwf : m.WF) (s : Segment) :
    ((flatMem m).drop (segBase s)).take (segSize s) =
      byteList (getSeg m s) := by
  have h1' : (byteList m.state).length = 1024 := hwf .state
  have h2' : (byteList m.input).length = 1024 := hwf .input
  have h3' : (byteList m.table).length = 4096 := hwf .table
  have h4' : (byteList m.output).length = 1024 := hwf .output
  have h5' : (byteList m.evalSeg).length = 256 := hwf .evalSeg
  have h6' : (byteList m.scratch).length = 256 := hwf .scratch
  unfold flatMem
  simp only [List.append_assoc]
  cases s
  · simp [segBase, segSize, getSeg, List.take_append_of_le_length, h1']
  · simp only [segBase, segSize, getSeg]
    rw [drop_append_ge _ _ _ (by omega), h1', Nat.sub_self,
      List.drop_zero, List.take_append_of_le_length (by omega), ← h2',
      List.take_length]
  · simp only [segBase, segSize, getSeg]
    rw [drop_append_ge _ _ _ (by omega), h1',
      show 2048 - 1024 = 1024 from rfl,
      drop_append_ge _ _ _ (by omega), h2', Nat.sub_self,
      List.drop_zero, List.take_append_of_le_length (by omega), ← h3',
      List.take_length]
  · simp only [segBase, segSize, getSeg]
    rw [drop_append_ge _ _ _ (by omega), h1',
      show 6144 - 1024 = 5120 from rfl,
      drop_append_ge _ _ _ (by omega), h2',
      show 5120 - 1024 = 4096 from rfl,
      drop_append_ge _ _ _ (by omega), h3', Nat.sub_self,
      List.drop_zero, List.take_append_of_le_length (by omega), ← h4',
      List.take_length]
  · simp only [segBase, segSize, getSeg]
    rw [drop_append_ge _ _ _ (by omega), h1',
      show 7168 - 1024 = 6144 from rfl,
      drop_append_ge _ _ _ (by omega), h2',
      show 6144 - 1024 = 5120 from rfl,
      drop_append_ge _ _ _ (by omega), h3',
      show 5120 - 4096 = 1024 from rfl,
      drop_append_ge _ _ _ (by omega), h4', Nat.sub_self,
      List.drop_zero, List.take_append_of_le_length (by omega), ← h5',
      List.take_length]
  · simp only [segBase, segSize, getSeg]
    rw [drop_append_ge _ _ _ (by omega), h1',
      show 7424 - 1024 = 6400 from rfl,
      drop_append_ge _ _ _ (by omega), h2',
      show 6400 - 1024 = 5376 from rfl,
      drop_append_ge _ _ _ (by omega), h3',
      show 5376 - 4096 = 1280 from rfl,
      drop_append_ge _ _ _ (by omega), h4',
      show 1280 - 1024 = 256 from rfl,
      drop_append_ge _ _ _ (by omega), h5', Nat.sub_self,
      List.drop_zero, ← h6', List.take_length]

theorem wasmMemOf_seg_slice (m : Mem) (hwf : m.WF) (s : Segment) :
    ((wasmMemOf m).drop (segBase s)).take (segSize s) =
      byteList (getSeg m s) := by
  unfold wasmMemOf
  have hfl := flatMem_length m hwf
  have hle := segBase_add_segSize_le s
  rw [List.drop_append_of_le_length (by omega),
    List.take_append_of_le_length (by simp [List.length_drop, hfl]; omega)]
  exact flatMem_seg_slice m hwf s

theorem wasmMemOf_state (m : Mem) (hwf : m.WF) :
    (wasmMemOf m).take 1024 = byteList m.state := by
  simpa [segBase, segSize, getSeg] using wasmMemOf_seg_slice m hwf .state

theorem wasmMemOf_output (m : Mem) (hwf : m.WF) :
    ((wasmMemOf m).drop 6144).take 1024 = byteList m.output := by
  simpa [segBase, segSize, getSeg] using wasmMemOf_seg_slice m hwf .output

theorem stateHash_wasmMemOf (m : Mem) (hwf : m.WF) :
    stateHashBytes (ofBytesList ((wasmMemOf m).take 1024)) = stateHash m := by
  unfold stateHash stateHashBytes
  rw [byteList_ofBytesList, wasmMemOf_state m hwf]
  rfl

theorem byteList_zeroBytes (n : Nat) :
    byteList (zeroBytes n) = List.replicate n 0 := rfl

theorem replicate_add_aux : ∀ (m n : Nat) (a : UInt8),
    List.replicate m a ++ List.replicate n a = List.replicate (m + n) a
  | 0, n, a => by simp
  | m + 1, n, a => by
      simp only [List.replicate_succ, List.cons_append, Nat.succ_add]
      rw [replicate_add_aux m n a]

theorem flatMem_defaultMem :
    flatMem defaultMem = List.replicate 7680 0 := by
  simp only [flatMem, defaultMem, byteList_zeroBytes, segSize,
    replicate_add_aux]

theorem wasmMemOf_defaultMem :
    wasmMemOf defaultMem = List.replicate 65536 0 := by
  simp only [wasmMemOf, flatMem_defaultMem, replicate_add_aux]

/-- `List.getD` on a slice `((l.drop a).take n)` agrees with `l.getD (a + i)`
    for `i < n` and `a + n ≤ l.length`. -/
theorem getD_drop_take {α : Type} (l : List α) (a n i : Nat) (d : α)
    (hi : i < n) (hlen : a + n ≤ l.length) :
    ((l.drop a).take n).getD i d = l.getD (a + i) d := by
  have h1 : i < ((l.drop a).take n).length := by
    simp [List.length_take, List.length_drop]; omega
  have h2 : a + i < l.length := by omega
  simp [List.getD_eq_getElem?_getD, List.getElem?_eq_getElem h1,
    List.getElem?_eq_getElem h2]

/-- `WVal.readLE` equals `decodeLE` on the `len`-byte slice at `addr`. -/
theorem readLE_eq_decodeLE_slice :
    ∀ (len : Nat) (bs : List UInt8) (addr : Nat),
      addr + len ≤ bs.length →
      WVal.readLE bs addr len =
        decodeLE (((bs.drop addr).take len).map UInt8.toNat)
  | 0, bs, addr, _ => by simp [WVal.readLE, decodeLE]
  | len + 1, bs, addr, hlen => by
      have ih := readLE_eq_decodeLE_slice len bs (addr + 1) (by omega)
      -- Show both sides equal `(bs.getD addr 0).toNat + 256 * readLE bs (addr+1) len`
      have hhead : (bs.drop addr).take (len + 1) =
          bs.getD addr 0 :: (bs.drop (addr + 1)).take len := by
        have hlt : addr < bs.length := by omega
        have hdrop : bs.drop addr = bs[addr] :: bs.drop (addr + 1) :=
          List.drop_eq_getElem_cons hlt
        rw [hdrop, List.take_succ_cons]
        simp [List.getD_eq_getElem?_getD, List.getElem?_eq_getElem hlt]
      rw [hhead, List.map_cons, decodeLE, ← ih]
      -- Now unfold WVal.readLE (len + 1) and shift indices
      unfold WVal.readLE
      have hfold : ∀ (k : Nat) (init : Nat),
          (List.range (k + 1)).foldl
            (fun acc i => acc + (bs.getD (addr + i) 0).toNat * 2 ^ (8 * i)) init =
          init + (bs.getD addr 0).toNat +
            256 * (List.range k).foldl
              (fun acc i => acc + (bs.getD (addr + 1 + i) 0).toNat * 2 ^ (8 * i)) 0 := by
        intro k
        induction k with
        | zero =>
            intro init
            simp [List.range_succ, List.range_zero]
        | succ k' ihk =>
            intro init
            rw [List.range_succ, List.foldl_append, List.foldl_cons, List.foldl_nil,
              ihk init, List.range_succ, List.foldl_append, List.foldl_cons,
              List.foldl_nil]
            have hpow : 2 ^ (8 * (k' + 1)) = 256 * 2 ^ (8 * k') := by
              rw [Nat.mul_add, Nat.pow_add, Nat.mul_comm (2 ^ (8 * k'))]
            have hidx : addr + (k' + 1) = addr + 1 + k' := by omega
            rw [hidx, hpow, Nat.mul_add]
            have hmul : (bs.getD (addr + 1 + k') 0).toNat * (256 * 2 ^ (8 * k')) =
                256 * ((bs.getD (addr + 1 + k') 0).toNat * 2 ^ (8 * k')) := by
              rw [← Nat.mul_assoc, Nat.mul_comm _ 256, Nat.mul_assoc]
            omega
      have h0 := hfold len 0
      omega

theorem readLE_wasmMemOf (m : Mem) (hwf : m.WF) (s : Segment)
    (off len : Nat) (hbounds : off + len ≤ segSize s) :
    WVal.readLE (wasmMemOf m) (segBase s + off) len =
      decodeLE ((((byteList (getSeg m s)).drop off).take len).map UInt8.toNat) := by
  have hmemlen := wasmMemOf_length m hwf
  have hsegle := segBase_add_segSize_le s
  rw [readLE_eq_decodeLE_slice len (wasmMemOf m) (segBase s + off) (by omega)]
  have hslice : ((wasmMemOf m).drop (segBase s + off)).take len =
      ((byteList (getSeg m s)).drop off).take len := by
    rw [← wasmMemOf_seg_slice m hwf s, List.drop_take, List.take_take,
      List.drop_drop, Nat.min_eq_left (by omega)]
  rw [hslice]

/-- `(List.range len).map (WVal.leByte n)` equals `(encodeLE len n).map UInt8.ofNat`. -/
theorem range_leByte_eq_encodeLE : ∀ (len n : Nat),
    (List.range len).map (fun i => WVal.leByte n i) =
      (encodeLE len n).map (fun x => UInt8.ofNat x)
  | 0, n => rfl
  | len + 1, n => by
      have hshift : (List.range (len + 1)).map (fun i => WVal.leByte n i) =
          WVal.leByte n 0 :: (List.range len).map (fun i => WVal.leByte (n / 256) i) := by
        rw [List.range_succ_eq_map, List.map_cons, List.map_map]
        congr 1
        apply List.map_congr_left
        intro i _
        simp only [Function.comp_apply, WVal.leByte]
        have hpow : 2 ^ (8 * (i + 1)) = 256 * 2 ^ (8 * i) := by
          rw [Nat.mul_add, Nat.pow_add, Nat.mul_comm (2 ^ (8 * i))]
        rw [hpow, Nat.div_div_eq_div_mul]
      rw [hshift, range_leByte_eq_encodeLE len (n / 256)]
      simp only [encodeLE, List.map_cons, WVal.leByte, Nat.mul_zero,
        Nat.pow_zero, Nat.div_one]
      congr 1
      apply UInt8.eq_of_toBitVec_eq
      apply BitVec.eq_of_toNat_eq
      simp [UInt8.toNat_ofNat]

/-- List splice helper: writing `bs` at `segBase s + off` inside `wasmMemOf m`
    produces `wasmMemOf (writeSegBytes m {seg := s, off := off, len := bs.length, isMut := true} bs)`. -/
theorem splice_append_left {α : Type} (a b bs : List α) (off : Nat)
    (h : off + bs.length ≤ a.length) :
    (a ++ b).take off ++ (bs ++ (a ++ b).drop (off + bs.length)) =
      (a.take off ++ bs ++ a.drop (off + bs.length)) ++ b := by
  rw [List.take_append_of_le_length (by omega),
    List.drop_append_of_le_length (by omega)]
  simp [List.append_assoc]

theorem splice_append_right {α : Type} (a b bs : List α) (off : Nat)
    (h : a.length ≤ off) :
    (a ++ b).take off ++ (bs ++ (a ++ b).drop (off + bs.length)) =
      a ++ (b.take (off - a.length) ++ (bs ++ b.drop (off - a.length + bs.length))) := by
  rw [List.take_append, List.drop_append]
  have h1 : a.take off = a := List.take_of_length_le h
  have h2 : a.drop (off + bs.length) = [] := List.drop_eq_nil_of_le (by omega)
  have h3 : off + bs.length - a.length = off - a.length + bs.length := by omega
  rw [h1, h2, h3, List.nil_append]
  simp [List.append_assoc]

theorem writeLE_wasmMemOf (m : Mem) (hwf : m.WF) (s : Segment)
    (off len n : Nat) (hbounds : off + len ≤ segSize s) :
    WVal.writeLE (wasmMemOf m) (segBase s + off) len n =
      wasmMemOf (writeSegBytes m ⟨s, off, len, true⟩
        ((encodeLE len n).map UInt8.ofNat)) := by
  unfold WVal.writeLE
  rw [range_leByte_eq_encodeLE len n]
  have hblen : ((encodeLE len n).map UInt8.ofNat).length = len := by
    simp [encodeLE_length]
  generalize ((encodeLE len n).map UInt8.ofNat) = bs at hblen ⊢
  have h1' : (byteList m.state).length = 1024 := hwf .state
  have h2' : (byteList m.input).length = 1024 := hwf .input
  have h3' : (byteList m.table).length = 4096 := hwf .table
  have h4' : (byteList m.output).length = 1024 := hwf .output
  have h5' : (byteList m.evalSeg).length = 256 := hwf .evalSeg
  have h6' : (byteList m.scratch).length = 256 := hwf .scratch
  have hfl : (flatMem m).length = 7680 := by
    unfold flatMem; simp only [List.length_append, h1', h2', h3', h4', h5', h6']
  have hsegle := segBase_add_segSize_le s
  unfold wasmMemOf
  rw [show segBase s + off + len = segBase s + off + bs.length by omega,
    List.append_assoc,
    splice_append_left (flatMem m) _ bs (segBase s + off) (by omega)]
  congr 1
  unfold flatMem writeSegBytes
  have h1' : (byteList m.state).length = 1024 := hwf .state
  cases s
  · simp only [segBase, segSize, getSeg, setSeg, byteList_ofBytesList,
      Nat.zero_add] at hbounds ⊢
    simp only [List.append_assoc]
    rw [splice_append_left (byteList m.state) _ bs off (by omega)]
    simp [List.append_assoc]
  · simp only [segBase, segSize, getSeg, setSeg, byteList_ofBytesList] at hbounds ⊢
    simp only [List.append_assoc]
    rw [splice_append_right (byteList m.state) _ bs (1024 + off) (by omega),
      h1', show 1024 + off - 1024 = off by omega,
      splice_append_left (byteList m.input) _ bs off (by omega)]
    simp [List.append_assoc]
  · simp only [segBase, segSize, getSeg, setSeg, byteList_ofBytesList] at hbounds ⊢
    simp only [List.append_assoc]
    rw [splice_append_right (byteList m.state) _ bs (2048 + off) (by omega),
      h1', show 2048 + off - 1024 = 1024 + off by omega,
      splice_append_right (byteList m.input) _ bs (1024 + off) (by omega),
      h2', show 1024 + off - 1024 = off by omega,
      splice_append_left (byteList m.table) _ bs off (by omega)]
    simp [List.append_assoc]
  · simp only [segBase, segSize, getSeg, setSeg, byteList_ofBytesList] at hbounds ⊢
    simp only [List.append_assoc]
    rw [splice_append_right (byteList m.state) _ bs (6144 + off) (by omega),
      h1', show 6144 + off - 1024 = 5120 + off by omega,
      splice_append_right (byteList m.input) _ bs (5120 + off) (by omega),
      h2', show 5120 + off - 1024 = 4096 + off by omega,
      splice_append_right (byteList m.table) _ bs (4096 + off) (by omega),
      h3', show 4096 + off - 4096 = off by omega,
      splice_append_left (byteList m.output) _ bs off (by omega)]
    simp [List.append_assoc]
  · simp only [segBase, segSize, getSeg, setSeg, byteList_ofBytesList] at hbounds ⊢
    simp only [List.append_assoc]
    rw [splice_append_right (byteList m.state) _ bs (7168 + off) (by omega),
      h1', show 7168 + off - 1024 = 6144 + off by omega,
      splice_append_right (byteList m.input) _ bs (6144 + off) (by omega),
      h2', show 6144 + off - 1024 = 5120 + off by omega,
      splice_append_right (byteList m.table) _ bs (5120 + off) (by omega),
      h3', show 5120 + off - 4096 = 1024 + off by omega,
      splice_append_right (byteList m.output) _ bs (1024 + off) (by omega),
      h4', show 1024 + off - 1024 = off by omega,
      splice_append_left (byteList m.evalSeg) _ bs off (by omega)]
    simp [List.append_assoc]
  · simp only [segBase, segSize, getSeg, setSeg, byteList_ofBytesList] at hbounds ⊢
    simp only [List.append_assoc]
    rw [splice_append_right (byteList m.state) _ bs (7424 + off) (by omega),
      h1', show 7424 + off - 1024 = 6400 + off by omega,
      splice_append_right (byteList m.input) _ bs (6400 + off) (by omega),
      h2', show 6400 + off - 1024 = 5376 + off by omega,
      splice_append_right (byteList m.table) _ bs (5376 + off) (by omega),
      h3', show 5376 + off - 4096 = 1280 + off by omega,
      splice_append_right (byteList m.output) _ bs (1280 + off) (by omega),
      h4', show 1280 + off - 1024 = 256 + off by omega,
      splice_append_right (byteList m.evalSeg) _ bs (256 + off) (by omega),
      h5', show 256 + off - 256 = off by omega]

theorem paddedTable_length (bs : ByteArray) :
    (byteList (paddedTable bs)).length = 4096 := by
  unfold paddedTable
  dsimp only
  by_cases h : (byteList bs).length ≤ segSize .table
  · rw [ite_eq_left h]
    simp only [byteList_ofBytesList, List.length_append,
      List.length_replicate, segSize] at h ⊢
    omega
  · rw [ite_eq_right h]
    simp only [byteList_ofBytesList, List.length_take, segSize] at h ⊢
    omega

theorem withTable_WF (prog : CoreProg) (m : Mem) (hwf : m.WF) :
    (withTable prog m).WF := by
  intro s
  cases s with
  | table =>
      simpa [withTable, getSeg, setSeg, segSize] using paddedTable_length prog.tableBytes
  | state => exact hwf .state
  | input => exact hwf .input
  | output => exact hwf .output
  | evalSeg => exact hwf .evalSeg
  | scratch => exact hwf .scratch

theorem encodeLE_decodeLE_bytes : ∀ (bs : List UInt8),
    (encodeLE bs.length (decodeLE (bs.map UInt8.toNat))).map UInt8.ofNat = bs
  | [] => rfl
  | b :: bs => by
      simp only [List.length_cons, List.map_cons, decodeLE, encodeLE]
      have hmod : (b.toNat + 256 * decodeLE (bs.map UInt8.toNat)) % 256 = b.toNat := by
        rw [Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt b.toNat_lt]
      have hdiv : (b.toNat + 256 * decodeLE (bs.map UInt8.toNat)) / 256 =
          decodeLE (bs.map UInt8.toNat) := by
        rw [Nat.add_mul_div_left _ _ (by decide), Nat.div_eq_of_lt b.toNat_lt,
          Nat.zero_add]
      rw [hmod, hdiv, encodeLE_decodeLE_bytes bs]
      congr 1
      exact UInt8.ofNat_toNat

theorem initialMem_withTable_dataSeg (bs : ByteArray) :
    WVal.writeLE (List.replicate 65536 0) 2048 4096
      (WVal.readLE (byteList (paddedTable bs)) 0 4096) =
    wasmMemOf (setSeg defaultMem .table (paddedTable bs)) := by
  have hlen := paddedTable_length bs
  rw [← wasmMemOf_defaultMem]
  rw [readLE_eq_decodeLE_slice 4096 (byteList (paddedTable bs)) 0 (by omega)]
  have htake : ((byteList (paddedTable bs)).drop 0).take 4096 =
      byteList (paddedTable bs) := by
    rw [List.drop_zero, ← hlen, List.take_length]
  rw [htake]
  have hw := writeLE_wasmMemOf defaultMem defaultMem_WF .table 0 4096
    (decodeLE ((byteList (paddedTable bs)).map UInt8.toNat)) (by decide)
  simp only [segBase, Nat.add_zero] at hw
  rw [hw]
  have henc : (encodeLE 4096 (decodeLE ((byteList (paddedTable bs)).map UInt8.toNat))).map
      UInt8.ofNat = byteList (paddedTable bs) := by
    rw [← hlen]
    exact encodeLE_decodeLE_bytes (byteList (paddedTable bs))
  rw [henc]
  congr 1
  unfold writeSegBytes
  simp only [getSeg, defaultMem, byteList_zeroBytes, segSize, hlen,
    List.take_zero, List.nil_append, List.drop_replicate, Nat.sub_self,
    List.replicate_zero, List.append_nil]
  rfl

/-! ## 1b. Layout-Parameterized Flat Linear-Memory Correspondence (`MemoryLayout`) -/

/-- Full `wasmPagesOf L`-page Wasm linear memory corresponding to `m` under layout `L`. -/
def wasmMemOfLayout (L : MemoryLayout) (m : Mem) : List UInt8 :=
  flatMem m ++ List.replicate (wasmPagesOf L * 65536 - L.totalBytes) 0

theorem wasmMemOfLayout_defaultMicro (m : Mem) :
    wasmMemOfLayout MemoryLayout.defaultMicro m = wasmMemOf m := rfl

theorem segBaseOf_defaultMicro (s : Segment) :
    segBaseOf MemoryLayout.defaultMicro s = segBase s := by
  cases s <;> rfl

theorem flatMem_length_layout (L : MemoryLayout) (m : Mem) (hwf : m.WFLayout L) :
    (flatMem m).length = L.totalBytes := by
  have h1 := hwf .state
  have h2 := hwf .input
  have h3 := hwf .table
  have h4 := hwf .output
  have h5 := hwf .evalSeg
  have h6 := hwf .scratch
  unfold flatMem MemoryLayout.totalBytes
  simp only [List.length_append, getSeg, segSizeOf] at h1 h2 h3 h4 h5 h6 ⊢
  omega

theorem wasmMemOfLayout_length (L : MemoryLayout) (m : Mem) (hwf : m.WFLayout L) :
    (wasmMemOfLayout L m).length = wasmPagesOf L * 65536 := by
  unfold wasmMemOfLayout
  have hle := totalBytes_le_wasmPages L
  rw [List.length_append, flatMem_length_layout L m hwf, List.length_replicate]
  omega

theorem flatMem_seg_slice_layout (L : MemoryLayout) (m : Mem) (hwf : m.WFLayout L) (s : Segment) :
    ((flatMem m).drop (segBaseOf L s)).take (segSizeOf L s) =
      byteList (getSeg m s) := by
  have h1' : (byteList m.state).length = L.stateBytes := hwf .state
  have h2' : (byteList m.input).length = L.inputBytes := hwf .input
  have h3' : (byteList m.table).length = L.tableBytes := hwf .table
  have h4' : (byteList m.output).length = L.outputBytes := hwf .output
  have h5' : (byteList m.evalSeg).length = L.evalBytes := hwf .evalSeg
  have h6' : (byteList m.scratch).length = L.scratchBytes := hwf .scratch
  unfold flatMem
  simp only [List.append_assoc]
  cases s
  · simp [segBaseOf, segSizeOf, getSeg, List.take_append_of_le_length, h1']
  · simp only [segBaseOf, segSizeOf, getSeg]
    rw [drop_append_ge _ _ _ (by omega), h1', Nat.sub_self,
      List.drop_zero, List.take_append_of_le_length (by omega), ← h2',
      List.take_length]
  · simp only [segBaseOf, segSizeOf, getSeg]
    rw [drop_append_ge _ _ _ (by omega), h1',
      show L.stateBytes + L.inputBytes - L.stateBytes = L.inputBytes by omega,
      drop_append_ge _ _ _ (by omega), h2', Nat.sub_self,
      List.drop_zero, List.take_append_of_le_length (by omega), ← h3',
      List.take_length]
  · simp only [segBaseOf, segSizeOf, getSeg]
    rw [drop_append_ge _ _ _ (by omega), h1',
      show L.stateBytes + L.inputBytes + L.tableBytes - L.stateBytes =
        L.inputBytes + L.tableBytes by omega,
      drop_append_ge _ _ _ (by omega), h2',
      show L.inputBytes + L.tableBytes - L.inputBytes = L.tableBytes by omega,
      drop_append_ge _ _ _ (by omega), h3', Nat.sub_self,
      List.drop_zero, List.take_append_of_le_length (by omega), ← h4',
      List.take_length]
  · simp only [segBaseOf, segSizeOf, getSeg]
    rw [drop_append_ge _ _ _ (by omega), h1',
      show L.stateBytes + L.inputBytes + L.tableBytes + L.outputBytes - L.stateBytes =
        L.inputBytes + L.tableBytes + L.outputBytes by omega,
      drop_append_ge _ _ _ (by omega), h2',
      show L.inputBytes + L.tableBytes + L.outputBytes - L.inputBytes =
        L.tableBytes + L.outputBytes by omega,
      drop_append_ge _ _ _ (by omega), h3',
      show L.tableBytes + L.outputBytes - L.tableBytes = L.outputBytes by omega,
      drop_append_ge _ _ _ (by omega), h4', Nat.sub_self,
      List.drop_zero, List.take_append_of_le_length (by omega), ← h5',
      List.take_length]
  · simp only [segBaseOf, segSizeOf, getSeg]
    rw [drop_append_ge _ _ _ (by omega), h1',
      show L.stateBytes + L.inputBytes + L.tableBytes + L.outputBytes + L.evalBytes - L.stateBytes =
        L.inputBytes + L.tableBytes + L.outputBytes + L.evalBytes by omega,
      drop_append_ge _ _ _ (by omega), h2',
      show L.inputBytes + L.tableBytes + L.outputBytes + L.evalBytes - L.inputBytes =
        L.tableBytes + L.outputBytes + L.evalBytes by omega,
      drop_append_ge _ _ _ (by omega), h3',
      show L.tableBytes + L.outputBytes + L.evalBytes - L.tableBytes =
        L.outputBytes + L.evalBytes by omega,
      drop_append_ge _ _ _ (by omega), h4',
      show L.outputBytes + L.evalBytes - L.outputBytes = L.evalBytes by omega,
      drop_append_ge _ _ _ (by omega), h5', Nat.sub_self,
      List.drop_zero, ← h6', List.take_length]

theorem wasmMemOfLayout_seg_slice (L : MemoryLayout) (m : Mem) (hwf : m.WFLayout L) (s : Segment) :
    ((wasmMemOfLayout L m).drop (segBaseOf L s)).take (segSizeOf L s) =
      byteList (getSeg m s) := by
  unfold wasmMemOfLayout
  have hfl := flatMem_length_layout L m hwf
  have hle := segBaseOf_add_segSizeOf_le L s
  rw [List.drop_append_of_le_length (by omega),
    List.take_append_of_le_length (by simp [List.length_drop, hfl]; omega)]
  exact flatMem_seg_slice_layout L m hwf s

theorem wasmMemOfLayout_state (L : MemoryLayout) (m : Mem) (hwf : m.WFLayout L) :
    (wasmMemOfLayout L m).take L.stateBytes = byteList m.state := by
  simpa [segBaseOf, segSizeOf, getSeg] using wasmMemOfLayout_seg_slice L m hwf .state

theorem stateHash_wasmMemOfLayout (L : MemoryLayout) (m : Mem) (hwf : m.WFLayout L) :
    stateHashBytes (ofBytesList ((wasmMemOfLayout L m).take L.stateBytes)) = stateHash m := by
  unfold stateHash stateHashBytes
  rw [byteList_ofBytesList, wasmMemOfLayout_state L m hwf]
  rfl

theorem readLE_wasmMemOfLayout (L : MemoryLayout) (m : Mem) (hwf : m.WFLayout L) (s : Segment)
    (off len : Nat) (hbounds : off + len ≤ segSizeOf L s) :
    WVal.readLE (wasmMemOfLayout L m) (segBaseOf L s + off) len =
      decodeLE ((((byteList (getSeg m s)).drop off).take len).map UInt8.toNat) := by
  have hmemlen := wasmMemOfLayout_length L m hwf
  have hsegle := segBaseOf_add_segSizeOf_le L s
  have hpg := totalBytes_le_wasmPages L
  rw [readLE_eq_decodeLE_slice len (wasmMemOfLayout L m) (segBaseOf L s + off) (by omega)]
  have hslice : ((wasmMemOfLayout L m).drop (segBaseOf L s + off)).take len =
      ((byteList (getSeg m s)).drop off).take len := by
    rw [← wasmMemOfLayout_seg_slice L m hwf s, List.drop_take, List.take_take,
      List.drop_drop, Nat.min_eq_left (by omega)]
  rw [hslice]

theorem writeLE_wasmMemOfLayout (L : MemoryLayout) (m : Mem) (hwf : m.WFLayout L) (s : Segment)
    (off len n : Nat) (hbounds : off + len ≤ segSizeOf L s) :
    WVal.writeLE (wasmMemOfLayout L m) (segBaseOf L s + off) len n =
      wasmMemOfLayout L (writeSegBytes m ⟨s, off, len, true⟩
        ((encodeLE len n).map UInt8.ofNat)) := by
  unfold WVal.writeLE
  rw [range_leByte_eq_encodeLE len n]
  have hblen : ((encodeLE len n).map UInt8.ofNat).length = len := by
    simp [encodeLE_length]
  generalize ((encodeLE len n).map UInt8.ofNat) = bs at hblen ⊢
  have h1' : (byteList m.state).length = L.stateBytes := hwf .state
  have h2' : (byteList m.input).length = L.inputBytes := hwf .input
  have h3' : (byteList m.table).length = L.tableBytes := hwf .table
  have h4' : (byteList m.output).length = L.outputBytes := hwf .output
  have h5' : (byteList m.evalSeg).length = L.evalBytes := hwf .evalSeg
  have h6' : (byteList m.scratch).length = L.scratchBytes := hwf .scratch
  have hfl : (flatMem m).length = L.totalBytes := flatMem_length_layout L m hwf
  have hsegle := segBaseOf_add_segSizeOf_le L s
  unfold wasmMemOfLayout
  rw [show segBaseOf L s + off + len = segBaseOf L s + off + bs.length by omega,
    List.append_assoc,
    splice_append_left (flatMem m) _ bs (segBaseOf L s + off) (by omega)]
  congr 1
  unfold flatMem writeSegBytes
  cases s
  · simp only [segBaseOf, segSizeOf, getSeg, setSeg, byteList_ofBytesList,
      Nat.zero_add] at hbounds ⊢
    simp only [List.append_assoc]
    rw [splice_append_left (byteList m.state) _ bs off (by omega)]
    simp [List.append_assoc]
  · simp only [segBaseOf, segSizeOf, getSeg, setSeg, byteList_ofBytesList] at hbounds ⊢
    simp only [List.append_assoc]
    rw [splice_append_right (byteList m.state) _ bs (L.stateBytes + off) (by omega),
      h1', show L.stateBytes + off - L.stateBytes = off by omega,
      splice_append_left (byteList m.input) _ bs off (by omega)]
    simp [List.append_assoc]
  · simp only [segBaseOf, segSizeOf, getSeg, setSeg, byteList_ofBytesList] at hbounds ⊢
    simp only [List.append_assoc]
    rw [splice_append_right (byteList m.state) _ bs (L.stateBytes + L.inputBytes + off) (by omega),
      h1', show L.stateBytes + L.inputBytes + off - L.stateBytes = L.inputBytes + off by omega,
      splice_append_right (byteList m.input) _ bs (L.inputBytes + off) (by omega),
      h2', show L.inputBytes + off - L.inputBytes = off by omega,
      splice_append_left (byteList m.table) _ bs off (by omega)]
    simp [List.append_assoc]
  · simp only [segBaseOf, segSizeOf, getSeg, setSeg, byteList_ofBytesList] at hbounds ⊢
    simp only [List.append_assoc]
    rw [splice_append_right (byteList m.state) _ bs (L.stateBytes + L.inputBytes + L.tableBytes + off) (by omega),
      h1', show L.stateBytes + L.inputBytes + L.tableBytes + off - L.stateBytes =
        L.inputBytes + L.tableBytes + off by omega,
      splice_append_right (byteList m.input) _ bs (L.inputBytes + L.tableBytes + off) (by omega),
      h2', show L.inputBytes + L.tableBytes + off - L.inputBytes = L.tableBytes + off by omega,
      splice_append_right (byteList m.table) _ bs (L.tableBytes + off) (by omega),
      h3', show L.tableBytes + off - L.tableBytes = off by omega,
      splice_append_left (byteList m.output) _ bs off (by omega)]
    simp [List.append_assoc]
  · simp only [segBaseOf, segSizeOf, getSeg, setSeg, byteList_ofBytesList] at hbounds ⊢
    simp only [List.append_assoc]
    rw [splice_append_right (byteList m.state) _ bs (L.stateBytes + L.inputBytes + L.tableBytes + L.outputBytes + off) (by omega),
      h1', show L.stateBytes + L.inputBytes + L.tableBytes + L.outputBytes + off - L.stateBytes =
        L.inputBytes + L.tableBytes + L.outputBytes + off by omega,
      splice_append_right (byteList m.input) _ bs (L.inputBytes + L.tableBytes + L.outputBytes + off) (by omega),
      h2', show L.inputBytes + L.tableBytes + L.outputBytes + off - L.inputBytes =
        L.tableBytes + L.outputBytes + off by omega,
      splice_append_right (byteList m.table) _ bs (L.tableBytes + L.outputBytes + off) (by omega),
      h3', show L.tableBytes + L.outputBytes + off - L.tableBytes =
        L.outputBytes + off by omega,
      splice_append_right (byteList m.output) _ bs (L.outputBytes + off) (by omega),
      h4', show L.outputBytes + off - L.outputBytes = off by omega,
      splice_append_left (byteList m.evalSeg) _ bs off (by omega)]
    simp [List.append_assoc]
  · simp only [segBaseOf, segSizeOf, getSeg, setSeg, byteList_ofBytesList] at hbounds ⊢
    simp only [List.append_assoc]
    rw [splice_append_right (byteList m.state) _ bs (L.stateBytes + L.inputBytes + L.tableBytes + L.outputBytes + L.evalBytes + off) (by omega),
      h1', show L.stateBytes + L.inputBytes + L.tableBytes + L.outputBytes + L.evalBytes + off - L.stateBytes =
        L.inputBytes + L.tableBytes + L.outputBytes + L.evalBytes + off by omega,
      splice_append_right (byteList m.input) _ bs (L.inputBytes + L.tableBytes + L.outputBytes + L.evalBytes + off) (by omega),
      h2', show L.inputBytes + L.tableBytes + L.outputBytes + L.evalBytes + off - L.inputBytes =
        L.tableBytes + L.outputBytes + L.evalBytes + off by omega,
      splice_append_right (byteList m.table) _ bs (L.tableBytes + L.outputBytes + L.evalBytes + off) (by omega),
      h3', show L.tableBytes + L.outputBytes + L.evalBytes + off - L.tableBytes =
        L.outputBytes + L.evalBytes + off by omega,
      splice_append_right (byteList m.output) _ bs (L.outputBytes + L.evalBytes + off) (by omega),
      h4', show L.outputBytes + L.evalBytes + off - L.outputBytes =
        L.evalBytes + off by omega,
      splice_append_right (byteList m.evalSeg) _ bs (L.evalBytes + off) (by omega),
      h5', show L.evalBytes + off - L.evalBytes = off by omega]

theorem flatMem_defaultMemLayout (L : MemoryLayout) :
    flatMem (defaultMemLayout L) = List.replicate L.totalBytes 0 := by
  simp only [flatMem, defaultMemLayout, byteList_zeroBytes, MemoryLayout.totalBytes,
    replicate_add_aux]

theorem wasmMemOfLayout_defaultMemLayout (L : MemoryLayout) :
    wasmMemOfLayout L (defaultMemLayout L) = List.replicate (wasmPagesOf L * 65536) 0 := by
  unfold wasmMemOfLayout
  rw [flatMem_defaultMemLayout L, replicate_add_aux]
  have hle := totalBytes_le_wasmPages L
  rw [show L.totalBytes + (wasmPagesOf L * 65536 - L.totalBytes) = wasmPagesOf L * 65536 by omega]

theorem withTableLayout_WF (L : MemoryLayout) (prog : CoreProg) (m : Mem) (hwf : m.WFLayout L) :
    (withTableLayout L prog m).WFLayout L := by
  intro s
  cases s with
  | table =>
      simpa [withTableLayout, getSeg, setSeg, segSizeOf] using paddedTableLayout_length L prog.tableBytes
  | state => exact hwf .state
  | input => exact hwf .input
  | output => exact hwf .output
  | evalSeg => exact hwf .evalSeg
  | scratch => exact hwf .scratch

theorem initialMem_withTableLayout_dataSeg (L : MemoryLayout) (bs : ByteArray) :
    WVal.writeLE (List.replicate (wasmPagesOf L * 65536) 0) (segBaseOf L .table) L.tableBytes
      (WVal.readLE (byteList (paddedTableLayout L bs)) 0 L.tableBytes) =
    wasmMemOfLayout L (setSeg (defaultMemLayout L) .table (paddedTableLayout L bs)) := by
  have hlen := paddedTableLayout_length L bs
  rw [← wasmMemOfLayout_defaultMemLayout L]
  rw [readLE_eq_decodeLE_slice L.tableBytes (byteList (paddedTableLayout L bs)) 0 (by omega)]
  have htake : ((byteList (paddedTableLayout L bs)).drop 0).take L.tableBytes =
      byteList (paddedTableLayout L bs) := by
    rw [List.drop_zero, ← hlen, List.take_length]
  rw [htake]
  have hw := writeLE_wasmMemOfLayout L (defaultMemLayout L) (defaultMemLayout_WF L) .table 0 L.tableBytes
    (decodeLE ((byteList (paddedTableLayout L bs)).map UInt8.toNat)) (by simp [segSizeOf])
  simp only [Nat.add_zero] at hw
  rw [hw]
  have henc : (encodeLE L.tableBytes (decodeLE ((byteList (paddedTableLayout L bs)).map UInt8.toNat))).map
      UInt8.ofNat = byteList (paddedTableLayout L bs) := by
    rw [← hlen]
    exact encodeLE_decodeLE_bytes (byteList (paddedTableLayout L bs))
  rw [henc]
  congr 1
  unfold writeSegBytes
  simp only [getSeg, defaultMemLayout, byteList_zeroBytes, segSizeOf, hlen,
    Nat.zero_add, List.take_zero, List.nil_append, List.drop_replicate, Nat.sub_self,
    List.replicate_zero, List.append_nil, ofBytesList_byteList]

/-! ## 2. Balanced-block `matchTables` invariants -/

/-- An instruction is "flat" (neither opens, splits, nor closes a block). -/
def isFlatInstr : AuditInstr → Prop
  | .block _ _ | .loop _ _ | .if_ _ _ | .else_ | .end_ => False
  | _ => True

/-- Structural well-nesting predicate for compiled instruction blocks. -/
inductive IsBalanced : List AuditInstr → Prop where
  | nil : IsBalanced []
  | flat (i : AuditInstr) : isFlatInstr i → IsBalanced [i]
  | append {a b : List AuditInstr} : IsBalanced a → IsBalanced b → IsBalanced (a ++ b)
  | block {p r : List WTy} {body : List AuditInstr} :
      IsBalanced body → IsBalanced ([.block p r] ++ body ++ [.end_])
  | loop {p r : List WTy} {body : List AuditInstr} :
      IsBalanced body → IsBalanced ([.loop p r] ++ body ++ [.end_])
  | ifElse {p r : List WTy} {t e : List AuditInstr} :
      IsBalanced t → IsBalanced e →
      IsBalanced ([.if_ p r] ++ t ++ [.else_] ++ e ++ [.end_])

/-- General suffix-preserving property of `matchTablesAux` on balanced code:
    processing `code` from `pos` leaves `stack` unchanged, prepends fixed
    entries `(e1, l1)` (independent of `fuel`, `rest`, `stack`, `ends`, `elses`)
    with keys in `[pos, pos + code.length)`, and continues identically on `rest`. -/
theorem matchTablesAux_balanced :
    ∀ {code : List AuditInstr}, IsBalanced code →
      ∀ (pos : Nat),
        ∃ (e1 l1 : List (Nat × Nat)),
          (∀ p ∈ e1, pos ≤ p.1 ∧ p.1 < pos + code.length) ∧
          (∀ p ∈ l1, pos ≤ p.1 ∧ p.1 < pos + code.length) ∧
          ∀ (fuel : Nat) (rest : List AuditInstr) (stack : List Nat)
            (ends elses : List (Nat × Nat)),
            code.length ≤ fuel →
            matchTablesAux fuel pos (code ++ rest) stack ends elses =
              matchTablesAux (fuel - code.length) (pos + code.length) rest
                stack (e1 ++ ends) (l1 ++ elses) := by
  intro code hbal
  induction hbal with
  | nil =>
      intro pos
      refine ⟨[], [], by simp, by simp, ?_⟩
      intro fuel rest stack ends elses _; simp
  | flat i hi =>
      intro pos
      refine ⟨[], [], by simp, by simp, ?_⟩
      intro fuel rest stack ends elses hfuel
      cases fuel with
      | zero => simp at hfuel
      | succ F =>
          cases i <;> first | exact False.elim hi | simp [matchTablesAux]
  | append ha hb iha ihb =>
      rename_i a b
      intro pos
      obtain ⟨e1, l1, he1, hl1, hm1⟩ := iha pos
      obtain ⟨e2, l2, he2, hl2, hm2⟩ := ihb (pos + a.length)
      refine ⟨e2 ++ e1, l2 ++ l1, ?_, ?_, ?_⟩
      · intro p hp
        simp only [List.mem_append] at hp
        rcases hp with hp | hp
        · have h := he2 p hp; simp only [List.length_append]; omega
        · have h := he1 p hp; simp only [List.length_append]; omega
      · intro p hp
        simp only [List.mem_append] at hp
        rcases hp with hp | hp
        · have h := hl2 p hp; simp only [List.length_append]; omega
        · have h := hl1 p hp; simp only [List.length_append]; omega
      · intro fuel rest stack ends elses hfuel
        simp only [List.length_append] at hfuel
        rw [List.append_assoc,
          hm1 fuel (b ++ rest) stack ends elses (by omega),
          hm2 (fuel - a.length) rest stack (e1 ++ ends) (l1 ++ elses) (by omega)]
        simp only [List.length_append, Nat.sub_sub, Nat.add_assoc, List.append_assoc]
  | block hbody ih =>
      rename_i p r body
      intro pos
      obtain ⟨e1, l1, he1, hl1, hm1⟩ := ih (pos + 1)
      refine ⟨(pos, pos + 1 + body.length) :: e1, l1, ?_, ?_, ?_⟩
      · intro q hq
        simp only [List.mem_cons] at hq
        rcases hq with rfl | hq
        · simp only [List.length_append, List.length_singleton]; omega
        · have h := he1 q hq
          simp only [List.length_append, List.length_singleton]; omega
      · intro q hq
        have h := hl1 q hq
        simp only [List.length_append, List.length_singleton]; omega
      · intro fuel rest stack ends elses hfuel
        simp only [List.length_append, List.length_singleton] at hfuel
        cases fuel with
        | zero => omega
        | succ F =>
            have hcons : ([AuditInstr.block p r] ++ body ++ [.end_]) ++ rest =
                .block p r :: (body ++ (.end_ :: rest)) := by
              simp [List.append_assoc]
            rw [hcons, matchTablesAux,
              hm1 F (.end_ :: rest) (pos :: stack) ends elses (by omega)]
            have hrem : F - body.length = (F - body.length - 1) + 1 := by omega
            rw [hrem, matchTablesAux]
            have hf : F - body.length - 1 =
                F + 1 - ([AuditInstr.block p r] ++ body ++ [AuditInstr.end_]).length := by
              simp only [List.length_append, List.length_singleton]; omega
            have hp : pos + 1 + body.length + 1 =
                pos + ([AuditInstr.block p r] ++ body ++ [AuditInstr.end_]).length := by
              simp only [List.length_append, List.length_singleton]; omega
            rw [hf, hp]
            rfl
  | loop hbody ih =>
      rename_i p r body
      intro pos
      obtain ⟨e1, l1, he1, hl1, hm1⟩ := ih (pos + 1)
      refine ⟨(pos, pos + 1 + body.length) :: e1, l1, ?_, ?_, ?_⟩
      · intro q hq
        simp only [List.mem_cons] at hq
        rcases hq with rfl | hq
        · simp only [List.length_append, List.length_singleton]; omega
        · have h := he1 q hq
          simp only [List.length_append, List.length_singleton]; omega
      · intro q hq
        have h := hl1 q hq
        simp only [List.length_append, List.length_singleton]; omega
      · intro fuel rest stack ends elses hfuel
        simp only [List.length_append, List.length_singleton] at hfuel
        cases fuel with
        | zero => omega
        | succ F =>
            have hcons : ([AuditInstr.loop p r] ++ body ++ [.end_]) ++ rest =
                .loop p r :: (body ++ (.end_ :: rest)) := by
              simp [List.append_assoc]
            rw [hcons, matchTablesAux,
              hm1 F (.end_ :: rest) (pos :: stack) ends elses (by omega)]
            have hrem : F - body.length = (F - body.length - 1) + 1 := by omega
            rw [hrem, matchTablesAux]
            have hf : F - body.length - 1 =
                F + 1 - ([AuditInstr.loop p r] ++ body ++ [AuditInstr.end_]).length := by
              simp only [List.length_append, List.length_singleton]; omega
            have hp : pos + 1 + body.length + 1 =
                pos + ([AuditInstr.loop p r] ++ body ++ [AuditInstr.end_]).length := by
              simp only [List.length_append, List.length_singleton]; omega
            rw [hf, hp]
            rfl
  | ifElse ht he iht ihe =>
      rename_i p r t e
      intro pos
      obtain ⟨et, lt, het, hlt, hmt⟩ := iht (pos + 1)
      obtain ⟨ee, le, hee, hle, hme⟩ := ihe (pos + 1 + t.length + 1)
      refine ⟨(pos, pos + 1 + t.length + 1 + e.length) :: (ee ++ et),
        le ++ (pos, pos + 1 + t.length) :: lt, ?_, ?_, ?_⟩
      · intro q hq
        simp only [List.mem_cons, List.mem_append] at hq
        rcases hq with rfl | hq | hq
        · simp only [List.length_append, List.length_singleton]; omega
        · have h := hee q hq
          simp only [List.length_append, List.length_singleton]; omega
        · have h := het q hq
          simp only [List.length_append, List.length_singleton]; omega
      · intro q hq
        simp only [List.mem_append, List.mem_cons] at hq
        rcases hq with hq | rfl | hq
        · have h := hle q hq
          simp only [List.length_append, List.length_singleton]; omega
        · simp only [List.length_append, List.length_singleton]; omega
        · have h := hlt q hq
          simp only [List.length_append, List.length_singleton]; omega
      · intro fuel rest stack ends elses hfuel
        simp only [List.length_append, List.length_singleton] at hfuel
        cases fuel with
        | zero => omega
        | succ F =>
            have hcons : ([AuditInstr.if_ p r] ++ t ++ [.else_] ++ e ++ [.end_]) ++ rest =
                .if_ p r :: (t ++ (.else_ :: (e ++ (.end_ :: rest)))) := by
              simp [List.append_assoc]
            rw [hcons, matchTablesAux,
              hmt F (.else_ :: (e ++ (.end_ :: rest))) (pos :: stack)
                ends elses (by omega)]
            have hrem1 : F - t.length = (F - t.length - 1) + 1 := by omega
            rw [hrem1, matchTablesAux,
              hme (F - t.length - 1) (.end_ :: rest) (pos :: stack)
                (et ++ ends) ((pos, pos + 1 + t.length) :: (lt ++ elses))
                (by omega)]
            have hrem2 : F - t.length - 1 - e.length =
                (F - t.length - 1 - e.length - 1) + 1 := by omega
            rw [hrem2, matchTablesAux]
            have hf : F - t.length - 1 - e.length - 1 =
                F + 1 - ([AuditInstr.if_ p r] ++ t ++ [AuditInstr.else_] ++ e ++ [AuditInstr.end_]).length := by
              simp only [List.length_append, List.length_singleton]; omega
            have hp : pos + 1 + t.length + 1 + e.length + 1 =
                pos + ([AuditInstr.if_ p r] ++ t ++ [AuditInstr.else_] ++ e ++ [AuditInstr.end_]).length := by
              simp only [List.length_append, List.length_singleton]; omega
            rw [hf, hp]
            simp only [List.cons_append, List.append_assoc]

theorem matchTablesAux_keys_ge :
    ∀ (fuel pos : Nat) (instrs : List AuditInstr) (stack : List Nat)
      (ends elses : List (Nat × Nat)),
      (∀ s ∈ stack, s < pos) →
      ∀ (k : Nat), (∀ s ∈ stack, s ≠ k) → k < pos →
        tableLookup (matchTablesAux fuel pos instrs stack ends elses).1 k =
          tableLookup ends k ∧
        tableLookup (matchTablesAux fuel pos instrs stack ends elses).2 k =
          tableLookup elses k := by
  intro fuel
  induction fuel with
  | zero => intro _ _ _ _ _ _ _ _ _; exact ⟨rfl, rfl⟩
  | succ F ih =>
      intro pos instrs stack ends elses hstack k hne hk
      cases instrs with
      | nil => exact ⟨rfl, rfl⟩
      | cons i rest =>
          cases i with
          | block _ _ | loop _ _ | if_ _ _ =>
              exact ih (pos + 1) rest (pos :: stack) ends elses
                (by intro s hs; simp at hs; rcases hs with rfl | hs; omega; have := hstack s hs; omega)
                k (by intro s hs; simp at hs; rcases hs with rfl | hs; omega; exact hne s hs)
                (by omega)
          | else_ =>
              cases stack with
              | nil =>
                  exact ih (pos + 1) rest [] ends elses (by simp) k (by simp) (by omega)
              | cons s ss =>
                  have hsk : s ≠ k := hne s (by simp)
                  have h1 := ih (pos + 1) rest (s :: ss) ends ((s, pos) :: elses)
                    (by intro x hx; have := hstack x hx; omega) k hne (by omega)
                  have hbeq : (s == k) = false := beq_false_of_ne hsk
                  have h2 : tableLookup ((s, pos) :: elses) k = tableLookup elses k := by
                    simp [tableLookup, List.find?, hbeq]
                  simpa [matchTablesAux, h2] using h1
          | end_ =>
              cases stack with
              | nil =>
                  exact ih (pos + 1) rest [] ends elses (by simp) k (by simp) (by omega)
              | cons s ss =>
                  have hsk : s ≠ k := hne s (by simp)
                  have h1 := ih (pos + 1) rest ss ((s, pos) :: ends) elses
                    (by intro x hx; have := hstack x (by simp [hx]); omega) k
                    (by intro x hx; exact hne x (by simp [hx])) (by omega)
                  have hbeq : (s == k) = false := beq_false_of_ne hsk
                  have h2 : tableLookup ((s, pos) :: ends) k = tableLookup ends k := by
                    simp [tableLookup, List.find?, hbeq]
                  simpa [matchTablesAux, h2] using h1
          | _ =>
              exact ih (pos + 1) rest stack ends elses
                (by intro s hs; have := hstack s hs; omega) k hne (by omega)

theorem tableLookup_append_of_not_mem (l1 l2 : List (Nat × Nat)) (k : Nat)
    (h : ∀ p ∈ l1, p.1 ≠ k) :
    tableLookup (l1 ++ l2) k = tableLookup l2 k := by
  induction l1 with
  | nil => rfl
  | cons p ps ih =>
      have hp : p.1 ≠ k := h p (by simp)
      have hps : ∀ q ∈ ps, q.1 ≠ k := fun q hq => h q (by simp [hq])
      have hbeq : (p.1 == k) = false := beq_false_of_ne hp
      simp only [List.cons_append, tableLookup, List.find?, hbeq]
      exact ih hps

theorem tableLookup_cons_eq (k v : Nat) (l : List (Nat × Nat)) :
    tableLookup ((k, v) :: l) k = some v := by
  simp [tableLookup]

/-- Given a prefix `pre` such that `matchTablesAux` reaches `(pre.length, stack)`
    with all stack entries `< pre.length` (e.g. any balanced prefix or outer
    control headers), an embedded `ifElse` at `pre.length` has exact `end` and
    `else` targets in `matchTables`. -/
theorem matchTables_ifElse (pre t e post : List AuditInstr)
    (ht : IsBalanced t) (he : IsBalanced e)
    (hpre : ∃ stack ends elses,
      (∀ s ∈ stack, s < pre.length) ∧
      ∀ fuel rest, pre.length ≤ fuel →
        matchTablesAux fuel 0 (pre ++ rest) [] [] [] =
          matchTablesAux (fuel - pre.length) pre.length rest stack ends elses) :
    let body := pre ++ ([.if_ [] []] ++ t ++ [.else_] ++ e ++ [.end_]) ++ post
    tableLookup (matchTables body).1 pre.length =
      some (pre.length + 1 + t.length + 1 + e.length) ∧
    tableLookup (matchTables body).2 pre.length =
      some (pre.length + 1 + t.length) := by
  obtain ⟨stack, ends, elses, hstack, hrun⟩ := hpre
  intro body
  have hlen : pre.length ≤ body.length + 1 := by
    simp only [body, List.length_append]; omega
  have h1 : matchTables body =
      matchTablesAux (body.length + 1 - pre.length) pre.length
        (([.if_ [] []] ++ t ++ [.else_] ++ e ++ [.end_]) ++ post) stack ends elses := by
    unfold matchTables
    have h0 := hrun (body.length + 1)
      (([.if_ [] []] ++ t ++ [.else_] ++ e ++ [.end_]) ++ post) hlen
    have hba : pre ++ ([.if_ [] []] ++ t ++ [.else_] ++ e ++ [.end_]) ++ post =
        pre ++ (([.if_ [] []] ++ t ++ [.else_] ++ e ++ [.end_]) ++ post) := by
      simp [List.append_assoc]
    simpa only [body, hba] using h0
  have hrem : body.length + 1 - pre.length =
      (1 + t.length + 1 + e.length + 1 + post.length) + 1 := by
    simp only [body, List.length_append, List.length_singleton]; omega
  rw [h1, hrem]
  have hcons : ([AuditInstr.if_ [] []] ++ t ++ [.else_] ++ e ++ [.end_]) ++ post =
      .if_ [] [] :: (t ++ (.else_ :: (e ++ (.end_ :: post)))) := by
    simp [List.append_assoc]
  rw [hcons, matchTablesAux]
  obtain ⟨et, lt, het, hlt, hmt⟩ := matchTablesAux_balanced ht (pre.length + 1)
  rw [hmt (1 + t.length + 1 + e.length + 1 + post.length)
    (.else_ :: (e ++ (.end_ :: post))) (pre.length :: stack) ends elses (by omega)]
  have hrem1 : 1 + t.length + 1 + e.length + 1 + post.length - t.length =
      (1 + e.length + 1 + post.length) + 1 := by omega
  rw [hrem1, matchTablesAux]
  obtain ⟨ee, le, hee, hle, hme⟩ :=
    matchTablesAux_balanced he (pre.length + 1 + t.length + 1)
  rw [hme (1 + e.length + 1 + post.length) (.end_ :: post) (pre.length :: stack)
    (et ++ ends) ((pre.length, pre.length + 1 + t.length) :: (lt ++ elses))
    (by omega)]
  have hrem2 : 1 + e.length + 1 + post.length - e.length =
      (1 + post.length) + 1 := by omega
  rw [hrem2, matchTablesAux]
  have htail := matchTablesAux_keys_ge (1 + post.length)
    (pre.length + 1 + t.length + 1 + e.length + 1) post stack
    ((pre.length, pre.length + 1 + t.length + 1 + e.length) :: (ee ++ (et ++ ends)))
    (le ++ (pre.length, pre.length + 1 + t.length) :: (lt ++ elses))
    (by intro s hs; have := hstack s hs; omega)
    pre.length
    (by intro s hs; have := hstack s hs; omega)
    (by omega)
  rw [htail.1, htail.2, tableLookup_cons_eq,
    tableLookup_append_of_not_mem le _ pre.length
      (by intro p hp; have := hle p hp; omega),
    tableLookup_cons_eq]
  exact ⟨rfl, rfl⟩

/-- Exact `end` lookup for an embedded `block ... end_` at `pre.length`. -/
theorem matchTables_block (pre inner post : List AuditInstr)
    (hinner : IsBalanced inner)
    (hpre : ∃ stack ends elses,
      (∀ s ∈ stack, s < pre.length) ∧
      ∀ fuel rest, pre.length ≤ fuel →
        matchTablesAux fuel 0 (pre ++ rest) [] [] [] =
          matchTablesAux (fuel - pre.length) pre.length rest stack ends elses) :
    let body := pre ++ ([.block [] []] ++ inner ++ [.end_]) ++ post
    tableLookup (matchTables body).1 pre.length =
      some (pre.length + 1 + inner.length) := by
  obtain ⟨stack, ends, elses, hstack, hrun⟩ := hpre
  intro body
  have hlen : pre.length ≤ body.length + 1 := by
    simp only [body, List.length_append]; omega
  have h1 : matchTables body =
      matchTablesAux (body.length + 1 - pre.length) pre.length
        (([.block [] []] ++ inner ++ [.end_]) ++ post) stack ends elses := by
    unfold matchTables
    have h0 := hrun (body.length + 1)
      (([.block [] []] ++ inner ++ [.end_]) ++ post) hlen
    have hba : pre ++ ([.block [] []] ++ inner ++ [.end_]) ++ post =
        pre ++ (([.block [] []] ++ inner ++ [.end_]) ++ post) := by
      simp [List.append_assoc]
    simpa only [body, hba] using h0
  have hrem : body.length + 1 - pre.length =
      (1 + inner.length + 1 + post.length) + 1 := by
    simp only [body, List.length_append, List.length_singleton]; omega
  rw [h1, hrem]
  have hcons : ([AuditInstr.block [] []] ++ inner ++ [.end_]) ++ post =
      .block [] [] :: (inner ++ (.end_ :: post)) := by
    simp [List.append_assoc]
  rw [hcons, matchTablesAux]
  obtain ⟨ei, li, hei, hli, hmi⟩ := matchTablesAux_balanced hinner (pre.length + 1)
  rw [hmi (1 + inner.length + 1 + post.length) (.end_ :: post)
    (pre.length :: stack) ends elses (by omega)]
  have hrem1 : 1 + inner.length + 1 + post.length - inner.length =
      (1 + post.length) + 1 := by omega
  rw [hrem1, matchTablesAux]
  have htail := matchTablesAux_keys_ge (1 + post.length)
    (pre.length + 1 + inner.length + 1) post stack
    ((pre.length, pre.length + 1 + inner.length) :: (ei ++ ends))
    (li ++ elses)
    (by intro s hs; have := hstack s hs; omega)
    pre.length
    (by intro s hs; have := hstack s hs; omega)
    (by omega)
  rw [htail.1, tableLookup_cons_eq]

/-- Prefix invariant `PreOk pre`: `matchTablesAux` on `pre ++ rest` reaches
    `pre.length` with some stack whose elements are all `< pre.length`. -/
def PreOk (pre : List AuditInstr) : Prop :=
  ∃ stack ends elses,
    (∀ s ∈ stack, s < pre.length) ∧
    ∀ fuel rest, pre.length ≤ fuel →
      matchTablesAux fuel 0 (pre ++ rest) [] [] [] =
        matchTablesAux (fuel - pre.length) pre.length rest stack ends elses

theorem preOk_nil : PreOk [] :=
  ⟨[], [], [], by simp, by intro fuel rest _; simp⟩

theorem preOk_append_balanced {pre mid : List AuditInstr}
    (hp : PreOk pre) (hm : IsBalanced mid) : PreOk (pre ++ mid) := by
  obtain ⟨stack, ends, elses, hstack, hrun⟩ := hp
  obtain ⟨e1, l1, _, _, hmid⟩ := matchTablesAux_balanced hm pre.length
  refine ⟨stack, e1 ++ ends, l1 ++ elses, ?_, ?_⟩
  · intro s hs; have := hstack s hs; simp only [List.length_append]; omega
  · intro fuel rest hfuel
    simp only [List.length_append] at hfuel ⊢
    rw [List.append_assoc, hrun fuel (mid ++ rest) (by omega),
      hmid (fuel - pre.length) rest stack ends elses (by omega)]
    rw [Nat.sub_sub]

theorem preOk_append_block {pre : List AuditInstr} (hp : PreOk pre)
    (p r : List WTy) : PreOk (pre ++ [.block p r]) := by
  obtain ⟨stack, ends, elses, hstack, hrun⟩ := hp
  refine ⟨pre.length :: stack, ends, elses, ?_, ?_⟩
  · intro s hs
    simp only [List.mem_cons, List.length_append, List.length_singleton] at hs ⊢
    rcases hs with rfl | hs
    · omega
    · have := hstack s hs; omega
  · intro fuel rest hfuel
    simp only [List.length_append, List.length_singleton] at hfuel ⊢
    rw [List.append_assoc, List.singleton_append, hrun fuel (.block p r :: rest) (by omega)]
    have hrem : fuel - pre.length = (fuel - (pre.length + 1)) + 1 := by omega
    rw [hrem, matchTablesAux]

theorem preOk_append_loop {pre : List AuditInstr} (hp : PreOk pre)
    (p r : List WTy) : PreOk (pre ++ [.loop p r]) := by
  obtain ⟨stack, ends, elses, hstack, hrun⟩ := hp
  refine ⟨pre.length :: stack, ends, elses, ?_, ?_⟩
  · intro s hs
    simp only [List.mem_cons, List.length_append, List.length_singleton] at hs ⊢
    rcases hs with rfl | hs
    · omega
    · have := hstack s hs; omega
  · intro fuel rest hfuel
    simp only [List.length_append, List.length_singleton] at hfuel ⊢
    rw [List.append_assoc, List.singleton_append, hrun fuel (.loop p r :: rest) (by omega)]
    have hrem : fuel - pre.length = (fuel - (pre.length + 1)) + 1 := by omega
    rw [hrem, matchTablesAux]

theorem preOk_append_if {pre : List AuditInstr} (hp : PreOk pre)
    (p r : List WTy) : PreOk (pre ++ [.if_ p r]) := by
  obtain ⟨stack, ends, elses, hstack, hrun⟩ := hp
  refine ⟨pre.length :: stack, ends, elses, ?_, ?_⟩
  · intro s hs
    simp only [List.mem_cons, List.length_append, List.length_singleton] at hs ⊢
    rcases hs with rfl | hs
    · omega
    · have := hstack s hs; omega
  · intro fuel rest hfuel
    simp only [List.length_append, List.length_singleton] at hfuel ⊢
    rw [List.append_assoc, List.singleton_append, hrun fuel (.if_ p r :: rest) (by omega)]
    have hrem : fuel - pre.length = (fuel - (pre.length + 1)) + 1 := by omega
    rw [hrem, matchTablesAux]

theorem preOk_append_else {pre : List AuditInstr} (hp : PreOk pre) :
    PreOk (pre ++ [.else_]) := by
  obtain ⟨stack, ends, elses, hstack, hrun⟩ := hp
  cases stack with
  | nil =>
      refine ⟨[], ends, elses, by simp, ?_⟩
      intro fuel rest hfuel
      simp only [List.length_append, List.length_singleton] at hfuel ⊢
      rw [List.append_assoc, List.singleton_append, hrun fuel (.else_ :: rest) (by omega)]
      have hrem : fuel - pre.length = (fuel - (pre.length + 1)) + 1 := by omega
      rw [hrem, matchTablesAux]
  | cons s ss =>
      refine ⟨s :: ss, ends, (s, pre.length) :: elses, ?_, ?_⟩
      · intro x hx
        have := hstack x hx
        simp only [List.length_append, List.length_singleton]; omega
      · intro fuel rest hfuel
        simp only [List.length_append, List.length_singleton] at hfuel ⊢
        rw [List.append_assoc, List.singleton_append, hrun fuel (.else_ :: rest) (by omega)]
        have hrem : fuel - pre.length = (fuel - (pre.length + 1)) + 1 := by omega
        rw [hrem, matchTablesAux]

/-! ## 3. Multi-step `stepN` combinators -/

/-- Execute `k` small steps of `wasmStep` (succeeding only if all `k`
    steps continue without trapping or returning early). -/
def stepN (mod : AuditModule) : Nat → WState → Option WState
  | 0, st => some st
  | k + 1, st =>
      match wasmStep mod st with
      | .cont st' => stepN mod k st'
      | _ => none

theorem stepN_zero (mod : AuditModule) (st : WState) :
    stepN mod 0 st = some st := rfl

theorem stepN_one (mod : AuditModule) (st st' : WState)
    (h : wasmStep mod st = .cont st') :
    stepN mod 1 st = some st' := by
  simp [stepN, h]

theorem stepN_add (mod : AuditModule) :
    ∀ (k1 k2 : Nat) (st : WState),
      stepN mod (k1 + k2) st = (stepN mod k1 st).bind (stepN mod k2)
  | 0, k2, st => by simp [stepN]
  | k1 + 1, k2, st => by
      rw [Nat.succ_add, stepN, stepN]
      cases wasmStep mod st with
      | cont st' => exact stepN_add mod k1 k2 st'
      | done _ => rfl
      | trap => rfl

theorem stepN_trans {mod : AuditModule} {k1 k2 : Nat} {s0 s1 s2 : WState}
    (h1 : stepN mod k1 s0 = some s1) (h2 : stepN mod k2 s1 = some s2) :
    stepN mod (k1 + k2) s0 = some s2 := by
  rw [stepN_add, h1]; exact h2

theorem evalWasmFuel_of_stepN (mod : AuditModule) :
    ∀ (k fuel : Nat) (st st' : WState) (res : List WVal × List UInt8),
      stepN mod k st = some st' →
      evalWasmFuel mod fuel st' = some res →
      evalWasmFuel mod (k + fuel) st = some res
  | 0, fuel, st, st', res, h1, h2 => by
      simp only [stepN, Option.some.injEq] at h1
      subst h1; simpa using h2
  | k + 1, fuel, st, st', res, h1, h2 => by
      rw [Nat.succ_add, evalWasmFuel]
      simp only [stepN] at h1
      cases hw : wasmStep mod st with
      | cont st1 =>
          rw [hw] at h1
          exact evalWasmFuel_of_stepN mod k fuel st1 st' res h1 h2
      | done _ => rw [hw] at h1; cases h1
      | trap => rw [hw] at h1; cases h1

theorem evalWasmFuel_done_one (mod : AuditModule) (st : WState)
    (vals : List WVal) (h : wasmStep mod st = .done vals) :
    evalWasmFuel mod 1 st = some (vals, st.mem) := by
  simp [evalWasmFuel, h]

theorem getElem?_pre_mid_post {α : Type} (pre mid post : List α) (k : Nat)
    (hk : k < mid.length) :
    (pre ++ mid ++ post)[pre.length + k]? = mid[k]? := by
  rw [List.append_assoc, List.getElem?_append_right (by omega)]
  have hsub : pre.length + k - pre.length = k := by omega
  rw [hsub, List.getElem?_append_left hk]

theorem getElem?_pre_single {α : Type} (pre post : List α) (x : α) :
    (pre ++ [x] ++ post)[pre.length]? = some x := by
  simp

/-! ## 4. Saturating i32 arithmetic & v128 lane equivalences -/

theorem s32_toIntOf_i32 (a : BitVec 32) :
    Val.toIntOf .i32 (BitVec.ofNat 128 a.toNat) = WVal.s32 a := by
  have ha : a.toNat < 2 ^ 32 := a.isLt
  have ha128 : a.toNat < 2 ^ 128 := by omega
  unfold Val.toIntOf Val.toSigned Val.maskToWidth WVal.s32
  simp only [Ty.isSigned, Ty.scalarWidth, ↓reduceIte, BitVec.toNat_ofNat,
    Nat.mod_eq_of_lt ha128, Nat.mod_eq_of_lt ha]
  rfl

theorem s64_ofInt_in_range (x : Int)
    (hlo : -(2 ^ 63 : Int) ≤ x) (hhi : x < 2 ^ 63) :
    WVal.s64 (BitVec.ofInt 64 x) = x := by
  unfold WVal.s64
  have htoInt : (BitVec.ofInt 64 x).toInt = x := by
    rw [BitVec.toInt_ofInt, Int.bmod_def]
    have hmod : x % (2 ^ 64 : Int) = if 0 ≤ x then x else x + 2 ^ 64 := by
      by_cases hx : 0 ≤ x
      · rw [ite_eq_left hx]; exact Int.emod_eq_of_lt hx (by omega)
      · rw [ite_eq_right hx]
        have h1 := Int.emod_eq_of_lt (a := x + 2 ^ 64) (b := 2 ^ 64) (by omega) (by omega)
        rwa [Int.add_emod_right] at h1
    split <;> omega
  rw [BitVec.toInt_eq_toNat_bmod] at htoInt
  have hlt : (BitVec.ofInt 64 x).toNat < 2 ^ 64 := (BitVec.ofInt 64 x).isLt
  by_cases h : (BitVec.ofInt 64 x).toNat < 2 ^ 63
  · rw [ite_eq_left h]
    rw [Int.bmod_def] at htoInt
    omega
  · rw [ite_eq_right h]
    rw [Int.bmod_def] at htoInt
    omega

theorem s64_i64ExtendI32S (a : BitVec 32) :
    WVal.s64 (BitVec.ofInt 64 (WVal.s32 a)) = WVal.s32 a := by
  have hr := s32_range a
  exact s64_ofInt_in_range (WVal.s32 a) (by omega) (by omega)

theorem bv64_ofInt_sub (x y : Int) :
    BitVec.ofInt 64 x - BitVec.ofInt 64 y = BitVec.ofInt 64 (x - y) := by
  rw [BitVec.sub_eq_add_neg, ← BitVec.ofInt_neg, ← BitVec.ofInt_add]
  rfl

/-- Exact clamping of an `i64` holding an in-range integer `x ∈ [-2^63, 2^63)`
    to `[-2^31, 2^31 - 1]` and wrapping to `i32` equals `clampPack 32 true x`. -/
theorem clampI64_to_i32_eq_clampPack (x : Int)
    (hlo : -(2 ^ 63 : Int) ≤ x) (hhi : x < 2 ^ 63) :
    let v0 : BitVec 64 := BitVec.ofInt 64 x
    let lo64 : BitVec 64 := BitVec.ofInt 64 (-(2 ^ 31 : Int))
    let hi64 : BitVec 64 := BitVec.ofInt 64 (2 ^ 31 - 1 : Int)
    let v1 : BitVec 64 := if WVal.s64 v0 < WVal.s64 lo64 then lo64 else v0
    let v2 : BitVec 64 := if WVal.s64 v1 > WVal.s64 hi64 then hi64 else v1
    BitVec.ofNat 32 (v2.toNat % 2 ^ 32) = clampPack 32 true x := by
  intro v0 lo64 hi64 v1 v2
  have hs0 : WVal.s64 v0 = x := s64_ofInt_in_range x hlo hhi
  have hsl : WVal.s64 lo64 = -(2 ^ 31 : Int) :=
    s64_ofInt_in_range (-(2 ^ 31 : Int)) (by decide) (by decide)
  have hsh : WVal.s64 hi64 = (2 ^ 31 - 1 : Int) :=
    s64_ofInt_in_range (2 ^ 31 - 1 : Int) (by decide) (by decide)
  have hv2 : v2 = BitVec.ofInt 64 (max (-(2 ^ 31 : Int)) (min (2 ^ 31 - 1 : Int) x)) := by
    show (if WVal.s64 v1 > WVal.s64 hi64 then hi64 else v1) = _
    by_cases h1 : x < -(2 ^ 31 : Int)
    · have hv1 : v1 = lo64 := by
        show (if WVal.s64 v0 < WVal.s64 lo64 then lo64 else v0) = lo64
        rw [hs0, hsl, ite_eq_left h1]
      rw [hv1, hsl, hsh, ite_eq_right (by omega)]
      have heq : (-(2 ^ 31 : Int)) = max (-(2 ^ 31 : Int)) (min (2 ^ 31 - 1 : Int) x) := by omega
      exact congrArg (BitVec.ofInt 64) heq
    · have hv1 : v1 = v0 := by
        show (if WVal.s64 v0 < WVal.s64 lo64 then lo64 else v0) = v0
        rw [hs0, hsl, ite_eq_right h1]
      rw [hv1, hs0, hsh]
      by_cases h2 : x > (2 ^ 31 - 1 : Int)
      · rw [ite_eq_left h2]
        have heq : (2 ^ 31 - 1 : Int) = max (-(2 ^ 31 : Int)) (min (2 ^ 31 - 1 : Int) x) := by omega
        exact congrArg (BitVec.ofInt 64) heq
      · rw [ite_eq_right h2]
        have heq : x = max (-(2 ^ 31 : Int)) (min (2 ^ 31 - 1 : Int) x) := by omega
        exact congrArg (BitVec.ofInt 64) heq
  rw [hv2]
  unfold clampPack
  simp only [show ¬(32 = 0) by decide, ↓reduceIte]
  have hc_lo : -(2 ^ 31 : Int) ≤ max (-(2 ^ 31 : Int)) (min (2 ^ 31 - 1 : Int) x) := by omega
  have hc_hi : max (-(2 ^ 31 : Int)) (min (2 ^ 31 - 1 : Int) x) < 2 ^ 31 := by omega
  generalize max (-(2 ^ 31 : Int)) (min (2 ^ 31 - 1 : Int) x) = c at hc_lo hc_hi ⊢
  apply BitVec.eq_of_toNat_eq
  simp only [BitVec.toNat_ofNat, BitVec.toNat_ofInt]
  have hmod : (c % (2 ^ 64 : Int)).toNat % 2 ^ 32 = (c % (2 ^ 32 : Int)).toNat := by
    by_cases hneg : 0 ≤ c
    · have h1 : c % (2 ^ 64 : Int) = c := Int.emod_eq_of_lt hneg (by omega)
      have h2 : c % (2 ^ 32 : Int) = c := Int.emod_eq_of_lt hneg (by omega)
      rw [h1, h2]
      exact Nat.mod_eq_of_lt (by omega)
    · have h1 : c % (2 ^ 64 : Int) = c + 2 ^ 64 := by
        have := Int.emod_eq_of_lt (a := c + 2 ^ 64) (b := 2 ^ 64) (by omega) (by omega)
        rwa [Int.add_emod_right] at this
      have h2 : c % (2 ^ 32 : Int) = c + 2 ^ 32 := by
        have := Int.emod_eq_of_lt (a := c + 2 ^ 32) (b := 2 ^ 32) (by omega) (by omega)
        rwa [Int.add_emod_right] at this
      rw [h1, h2]
      omega
  have hlt32 : (c % (2 ^ 32 : Int)).toNat < 2 ^ 32 := by omega
  rw [Nat.mod_eq_of_lt (Nat.mod_lt _ (by decide))]
  simpa using hmod

theorem satAdd_i32_eq_clamp (a b : BitVec 32) :
    let v0 : BitVec 64 := BitVec.ofInt 64 (WVal.s32 a) + BitVec.ofInt 64 (WVal.s32 b)
    let lo64 : BitVec 64 := BitVec.ofInt 64 (-(2 ^ 31 : Int))
    let hi64 : BitVec 64 := BitVec.ofInt 64 (2 ^ 31 - 1 : Int)
    let v1 : BitVec 64 := if WVal.s64 v0 < WVal.s64 lo64 then lo64 else v0
    let v2 : BitVec 64 := if WVal.s64 v1 > WVal.s64 hi64 then hi64 else v1
    BitVec.ofNat 32 (v2.toNat % 2 ^ 32) =
      BitVec.ofNat 32 (satAdd .i32 (BitVec.ofNat 128 a.toNat) (BitVec.ofNat 128 b.toNat)).toNat := by
  have ha := s32_range a
  have hb := s32_range b
  have hv0 : BitVec.ofInt 64 (WVal.s32 a) + BitVec.ofInt 64 (WVal.s32 b) =
      BitVec.ofInt 64 (WVal.s32 a + WVal.s32 b) :=
    (BitVec.ofInt_add (n := 64) (WVal.s32 a) (WVal.s32 b)).symm
  dsimp only
  rw [hv0, clampI64_to_i32_eq_clampPack (WVal.s32 a + WVal.s32 b) (by omega) (by omega)]
  unfold satAdd
  simp only [Ty.scalarWidth, Ty.isScalar, Ty.isSigned, Bool.not_true,
    show ¬(32 = 0) by decide, ↓reduceIte, s32_toIntOf_i32]
  apply BitVec.eq_of_toNat_eq
  have hlt : (clampPack 32 true (WVal.s32 a + WVal.s32 b)).toNat < 2 ^ 32 :=
    (clampPack 32 true _).isLt
  have hlt128 : (clampPack 32 true (WVal.s32 a + WVal.s32 b)).toNat < 2 ^ 128 := by omega
  simp [BitVec.toNat_ofNat, Nat.mod_eq_of_lt hlt128, Nat.mod_eq_of_lt hlt]

theorem satSub_i32_eq_clamp (a b : BitVec 32) :
    let v0 : BitVec 64 := BitVec.ofInt 64 (WVal.s32 a) - BitVec.ofInt 64 (WVal.s32 b)
    let lo64 : BitVec 64 := BitVec.ofInt 64 (-(2 ^ 31 : Int))
    let hi64 : BitVec 64 := BitVec.ofInt 64 (2 ^ 31 - 1 : Int)
    let v1 : BitVec 64 := if WVal.s64 v0 < WVal.s64 lo64 then lo64 else v0
    let v2 : BitVec 64 := if WVal.s64 v1 > WVal.s64 hi64 then hi64 else v1
    BitVec.ofNat 32 (v2.toNat % 2 ^ 32) =
      BitVec.ofNat 32 (satSub .i32 (BitVec.ofNat 128 a.toNat) (BitVec.ofNat 128 b.toNat)).toNat := by
  have ha := s32_range a
  have hb := s32_range b
  have hv0 : BitVec.ofInt 64 (WVal.s32 a) - BitVec.ofInt 64 (WVal.s32 b) =
      BitVec.ofInt 64 (WVal.s32 a - WVal.s32 b) :=
    bv64_ofInt_sub (WVal.s32 a) (WVal.s32 b)
  dsimp only
  rw [hv0, clampI64_to_i32_eq_clampPack (WVal.s32 a - WVal.s32 b) (by omega) (by omega)]
  unfold satSub
  simp only [Ty.scalarWidth, Ty.isScalar, Ty.isSigned, Bool.not_true,
    show ¬(32 = 0) by decide, ↓reduceIte, s32_toIntOf_i32]
  apply BitVec.eq_of_toNat_eq
  have hlt : (clampPack 32 true (WVal.s32 a - WVal.s32 b)).toNat < 2 ^ 32 :=
    (clampPack 32 true _).isLt
  have hlt128 : (clampPack 32 true (WVal.s32 a - WVal.s32 b)).toNat < 2 ^ 128 := by omega
  simp [BitVec.toNat_ofNat, Nat.mod_eq_of_lt hlt128, Nat.mod_eq_of_lt hlt]

theorem s32_mul_in_i64_range (a b : BitVec 32) :
    -(2 ^ 63 : Int) ≤ WVal.s32 a * WVal.s32 b ∧ WVal.s32 a * WVal.s32 b < 2 ^ 63 := by
  have ha := s32_range a
  have hb := s32_range b
  have hna : (WVal.s32 a).natAbs ≤ 2 ^ 31 := by omega
  have hnb : (WVal.s32 b).natAbs ≤ 2 ^ 31 := by omega
  have hprod : (WVal.s32 a * WVal.s32 b).natAbs ≤ 2 ^ 62 := by
    rw [Int.natAbs_mul]
    calc (WVal.s32 a).natAbs * (WVal.s32 b).natAbs
        ≤ 2 ^ 31 * 2 ^ 31 := Nat.mul_le_mul hna hnb
      _ = 2 ^ 62 := by decide
  omega

theorem fixMul_i32_eq_clamp (a b : BitVec 32) :
    let v0 : BitVec 64 := BitVec.ofInt 64 (WVal.s32 a) * BitVec.ofInt 64 (WVal.s32 b)
    let lo64 : BitVec 64 := BitVec.ofInt 64 (-(2 ^ 31 : Int))
    let hi64 : BitVec 64 := BitVec.ofInt 64 (2 ^ 31 - 1 : Int)
    let v1 : BitVec 64 := if WVal.s64 v0 < WVal.s64 lo64 then lo64 else v0
    let v2 : BitVec 64 := if WVal.s64 v1 > WVal.s64 hi64 then hi64 else v1
    BitVec.ofNat 32 (v2.toNat % 2 ^ 32) =
      BitVec.ofNat 32 (fixMul .i32 (BitVec.ofNat 128 a.toNat) (BitVec.ofNat 128 b.toNat)).toNat := by
  have ⟨hmul_lo, hmul_hi⟩ := s32_mul_in_i64_range a b
  have hv0 : BitVec.ofInt 64 (WVal.s32 a) * BitVec.ofInt 64 (WVal.s32 b) =
      BitVec.ofInt 64 (WVal.s32 a * WVal.s32 b) :=
    (BitVec.ofInt_mul (n := 64) (WVal.s32 a) (WVal.s32 b)).symm
  dsimp only
  rw [hv0, clampI64_to_i32_eq_clampPack (WVal.s32 a * WVal.s32 b) hmul_lo hmul_hi]
  unfold fixMul
  simp only [Ty.scalarWidth, Ty.isScalar, Ty.isSigned, Ty.fracBits,
    Bool.not_true, show ¬(32 = 0) by decide, ↓reduceIte, s32_toIntOf_i32,
    Nat.pow_zero, Int.ediv_one]
  apply BitVec.eq_of_toNat_eq
  have hlt : (clampPack 32 true (WVal.s32 a * WVal.s32 b)).toNat < 2 ^ 32 :=
    (clampPack 32 true _).isLt
  have hlt128 : (clampPack 32 true (WVal.s32 a * WVal.s32 b)).toNat < 2 ^ 128 := by omega
  simp [Nat.mod_eq_of_lt hlt128]

/-! ## 5. v128 lane equivalences (`Eval.evalLane` ≡ `WasmAudit`) -/

theorem encodeLE_getD_eq : ∀ (n v i : Nat), i < n →
    (encodeLE n v).getD i 0 = (v / 2 ^ (8 * i)) % 256
  | 0, _, _, hi => by omega
  | n + 1, v, 0, _ => by simp [encodeLE]
  | n + 1, v, i + 1, hi => by
      simp only [encodeLE, List.getD_eq_getElem?_getD, List.getElem?_cons_succ]
      have ih := encodeLE_getD_eq n (v / 256) i (by omega)
      simp only [List.getD_eq_getElem?_getD] at ih
      rw [ih]
      have hpow : 2 ^ (8 * (i + 1)) = 256 * 2 ^ (8 * i) := by
        rw [Nat.mul_add, Nat.pow_add, Nat.mul_comm (2 ^ (8 * i))]
      rw [hpow, Nat.div_div_eq_div_mul]

theorem bytesOf128_eq_range (a : BitVec 128) :
    bytesOf128 a = (List.range 16).map (fun i => laneU 8 a i) := by
  apply List.ext_getElem
  · simp [bytesOf128, encodeLE_length]
  · intro i h1 h2
    simp only [List.getElem_map, List.getElem_range]
    have hlt : i < 16 := by simpa [bytesOf128, encodeLE_length] using h1
    have h := encodeLE_getD_eq 16 a.toNat i hlt
    have h1' : i < (encodeLE 16 a.toNat).length := h1
    simp only [List.getD_eq_getElem?_getD, List.getElem?_eq_getElem h1',
      Option.getD_some] at h
    exact h

theorem lanes16Of128_eq_range (a : BitVec 128) :
    lanes16Of128 a = (List.range 8).map (fun i => laneU 16 a i) := by
  unfold lanes16Of128 laneU
  apply List.map_congr_left
  intro i _
  have hpow : (65536 : Nat) ^ i = 2 ^ (16 * i) := by
    rw [show (65536 : Nat) = 2 ^ 16 by decide, ← Nat.pow_mul]
  rw [hpow]

theorem decodeLE_map_range : ∀ (n : Nat) (f : Nat → Nat),
    decodeLE ((List.range n).map f) =
      (List.range n).foldl (fun acc i => acc + f i * 2 ^ (8 * i)) 0
  | 0, _ => rfl
  | n + 1, f => by
      rw [List.range_succ, List.map_append, List.map_singleton,
        List.foldl_append, List.foldl_cons, List.foldl_nil,
        ← decodeLE_map_range n f]
      have happ : ∀ (l : List Nat) (x : Nat),
          decodeLE (l ++ [x]) = decodeLE l + x * 2 ^ (8 * l.length) := by
        intro l x
        induction l with
        | nil => simp [decodeLE]
        | cons y ys ih =>
            simp only [List.cons_append, List.length_cons, decodeLE, ih]
            have hpow : 2 ^ (8 * (ys.length + 1)) = 256 * 2 ^ (8 * ys.length) := by
              rw [Nat.mul_add, Nat.pow_add, Nat.mul_comm (2 ^ (8 * ys.length))]
            rw [hpow, Nat.mul_add]
            have hmul : 256 * (x * 2 ^ (8 * ys.length)) =
                x * (256 * 2 ^ (8 * ys.length)) := by
              rw [← Nat.mul_assoc, Nat.mul_comm 256 x, Nat.mul_assoc]
            omega
      rw [happ, List.length_map, List.length_range]

theorem packBytes128_eq_packLanes8 (f : Nat → Nat) :
    packBytes128 ((List.range 16).map f) = packLanes 8 16 f := by
  unfold packBytes128 packLanes
  rw [decodeLE_map_range 16 f]

theorem packLanes16_eq_packLanes16 (f : Nat → Nat) (hf : ∀ i < 8, f i < 65536) :
    packLanes16 ((List.range 8).map f) = packLanes 16 8 f := by
  unfold packLanes16 packBytes128 packLanes
  apply congrArg (BitVec.ofNat 128)
  have hgen : ∀ (k : Nat), k ≤ 8 →
      decodeLE (((List.range k).map f).flatMap (fun x => encodeLE 2 x)) =
        (List.range k).foldl (fun acc i => acc + f i * 2 ^ (16 * i)) 0 := by
    intro k
    induction k with
    | zero => intro _; rfl
    | succ k ih =>
        intro hk
        rw [List.range_succ, List.map_append, List.map_singleton,
          List.flatMap_append, List.flatMap_cons, List.flatMap_nil,
          List.append_nil, List.foldl_append, List.foldl_cons, List.foldl_nil]
        have happ : ∀ (l : List Nat) (a b : Nat),
            decodeLE (l ++ [a, b]) = decodeLE l + (a + 256 * b) * 2 ^ (8 * l.length) := by
          intro l a b
          induction l with
          | nil => simp [decodeLE]
          | cons y ys ihy =>
              simp only [List.cons_append, List.length_cons, decodeLE, ihy]
              have hpow : 2 ^ (8 * (ys.length + 1)) = 256 * 2 ^ (8 * ys.length) := by
                rw [Nat.mul_add, Nat.pow_add, Nat.mul_comm (2 ^ (8 * ys.length))]
              rw [hpow, Nat.mul_add]
              have hmul : 256 * ((a + 256 * b) * 2 ^ (8 * ys.length)) =
                  (a + 256 * b) * (256 * 2 ^ (8 * ys.length)) := by
                rw [← Nat.mul_assoc, Nat.mul_comm 256 _, Nat.mul_assoc]
              omega
        have hlen : (((List.range k).map f).flatMap (fun x => encodeLE 2 x)).length = 2 * k := by
          clear ih happ hk
          induction k with
          | zero => rfl
          | succ m ihm =>
              rw [List.range_succ, List.map_append, List.map_singleton,
                List.flatMap_append, List.flatMap_cons, List.flatMap_nil,
                List.append_nil, List.length_append, ihm]
              simp [encodeLE]
              omega
        have henc : encodeLE 2 (f k) = [f k % 256, (f k / 256) % 256] := rfl
        rw [henc, happ, ih (by omega), hlen]
        have hfk := hf k (by omega)
        have hrec : f k % 256 + 256 * (f k / 256 % 256) = f k := by omega
        have h82 : 8 * (2 * k) = 16 * k := by omega
        rw [hrec, h82]
  exact hgen 8 (Nat.le_refl 8)

theorem evalLane_swizzle_eq (a ix : BitVec 128) :
    (evalLane .swizzle a ix).1 =
      let byteOf (n k : Nat) : Nat := (n / 2 ^ (8 * k)) % 256
      BitVec.ofNat 128 ((List.range 16).foldl (fun acc i =>
        let k := byteOf ix.toNat i
        acc + (if k < 16 then byteOf a.toNat k else 0) * 2 ^ (8 * i)) 0) := by
  simp only [evalLane, laneSwizzle, bytesOf128_eq_range, List.map_map]
  have hcongr : List.map (Function.comp (fun i =>
      if i < 16 then (List.map (fun i => laneU 8 a i) (List.range 16)).getD i 0 else 0)
      (fun i => laneU 8 ix i)) (List.range 16) =
      (List.range 16).map (fun i =>
        let k := (ix.toNat / 2 ^ (8 * i)) % 256
        if k < 16 then (a.toNat / 2 ^ (8 * k)) % 256 else 0) := by
    apply List.map_congr_left
    intro i _
    simp only [Function.comp_apply, laneU]
    split
    · rename_i hk
      have hk' : (ix.toNat / 2 ^ (8 * i)) % 256 < 16 := by simpa using hk
      have hlen' : (ix.toNat / 2 ^ (8 * i)) % 256 <
          (List.map (fun i => a.toNat / 2 ^ (8 * i) % 256) (List.range 16)).length := by
        simp [hk']
      simp only [show (2 : Nat) ^ 8 = 256 by decide]
      rw [List.getD_eq_getElem?_getD, List.getElem?_eq_getElem hlen']
      simp
    · rfl
  rw [hcongr, packBytes128_eq_packLanes8]
  rfl

theorem evalLane_dotI16_eq (a b : BitVec 128) :
    (evalLane .dotI16 a b).1 =
      packLanes 32 4 (fun j =>
        (((sLane 16 a (2 * j) * sLane 16 b (2 * j) +
          sLane 16 a (2 * j + 1) * sLane 16 b (2 * j + 1)) %
          4294967296).toNat)) := by
  simp only [evalLane, laneDot, lanes16Of128_eq_range, packLanes]
  apply congrArg (BitVec.ofNat 128)
  have hgen : ∀ (k : Nat), k ≤ 4 →
      (List.range k).foldl (fun acc j =>
        acc + ((sNat 16 ((List.map (fun i => laneU 16 a i) (List.range 8)).getD (2 * j) 0) *
                sNat 16 ((List.map (fun i => laneU 16 b i) (List.range 8)).getD (2 * j) 0) +
                sNat 16 ((List.map (fun i => laneU 16 a i) (List.range 8)).getD (2 * j + 1) 0) *
                sNat 16 ((List.map (fun i => laneU 16 b i) (List.range 8)).getD (2 * j + 1) 0)) %
                (2 ^ 32 : Int)).toNat * (2 ^ 32) ^ j) 0 =
      (List.range k).foldl (fun acc j =>
        acc + (((sLane 16 a (2 * j) * sLane 16 b (2 * j) +
                sLane 16 a (2 * j + 1) * sLane 16 b (2 * j + 1)) %
                4294967296).toNat) * 2 ^ (32 * j)) 0 := by
    intro k
    induction k with
    | zero => intro _; rfl
    | succ k ih =>
        intro hk
        rw [List.range_succ (n := k), List.foldl_append, List.foldl_cons, List.foldl_nil,
          List.foldl_append, List.foldl_cons, List.foldl_nil, ih (by omega)]
        congr 1
        have hget : ∀ (x : BitVec 128) (m : Nat), m < 8 →
            (List.map (fun i => laneU 16 x i) (List.range 8)).getD m 0 = laneU 16 x m := by
          intro x m hm
          have hlen : m < (List.map (fun i => laneU 16 x i) (List.range 8)).length := by simp; omega
          rw [List.getD_eq_getElem?_getD, List.getElem?_eq_getElem hlen]
          simp
        rw [hget a (2 * k) (by omega), hget b (2 * k) (by omega),
          hget a (2 * k + 1) (by omega), hget b (2 * k + 1) (by omega)]
        have hs : ∀ (x : BitVec 128) (m : Nat), sNat 16 (laneU 16 x m) = sLane 16 x m := by
          intro x m; rfl
        rw [hs, hs, hs, hs, ← Nat.pow_mul]
        rfl
  exact hgen 4 (Nat.le_refl 4)

theorem evalLane_splat8_eq (v : BitVec 32) :
    (evalLane .splat8 (BitVec.ofNat 128 v.toNat) 0).1 =
      BitVec.ofNat 128 ((List.range 16).foldl
        (fun acc i => acc + (v.toNat % 256) * 2 ^ (8 * i)) 0) := by
  have hlt : v.toNat < 2 ^ 128 := Nat.lt_trans v.isLt (by decide)
  simp only [evalLane, BitVec.toNat_ofNat, Nat.mod_eq_of_lt hlt]
  have hrep : List.replicate 16 (v.toNat % 256) =
      (List.range 16).map (fun _ => v.toNat % 256) := rfl
  rw [hrep, packBytes128_eq_packLanes8]
  rfl

theorem evalLane_splat16_eq (v : BitVec 32) :
    (evalLane .splat16 (BitVec.ofNat 128 v.toNat) 0).1 =
      BitVec.ofNat 128 ((List.range 8).foldl
        (fun acc i => acc + (v.toNat % 65536) * 2 ^ (16 * i)) 0) := by
  have hlt : v.toNat < 2 ^ 128 := Nat.lt_trans v.isLt (by decide)
  simp only [evalLane, BitVec.toNat_ofNat, Nat.mod_eq_of_lt hlt]
  have hrep : List.replicate 8 (v.toNat % 65536) =
      (List.range 8).map (fun _ => v.toNat % 65536) := rfl
  rw [hrep, packLanes16_eq_packLanes16 (fun _ => v.toNat % 65536)
    (fun _ _ => Nat.mod_lt _ (by decide))]
  rfl

theorem evalLane_extract8_eq (a : BitVec 128) (lane : Nat) (hl : lane < 16) :
    BitVec.ofNat 32 (evalLane (.extract8 lane) a 0).1.toNat =
      BitVec.ofNat 32 ((a.toNat / 2 ^ (8 * lane)) % 256) := by
  simp only [evalLane, bytesOf128, encodeLE_getD_eq 16 a.toNat lane hl,
    BitVec.toNat_ofNat]
  have hlt : (a.toNat / 2 ^ (8 * lane)) % 256 < 2 ^ 128 :=
    Nat.lt_trans (Nat.mod_lt _ (by decide)) (by decide)
  rw [Nat.mod_eq_of_lt hlt]

theorem evalLane_extract16_eq (a : BitVec 128) (lane : Nat) (hl : lane < 8) :
    BitVec.ofNat 32 (evalLane (.extract16 lane) a 0).1.toNat =
      BitVec.ofNat 32 ((a.toNat / 2 ^ (16 * lane)) % 65536) := by
  simp only [evalLane, lanes16Of128_eq_range, BitVec.toNat_ofNat]
  have hlen : lane < (List.map (fun i => laneU 16 a i) (List.range 8)).length := by simp; omega
  have hget : (List.map (fun i => laneU 16 a i) (List.range 8)).getD lane 0 =
      laneU 16 a lane := by
    rw [List.getD_eq_getElem?_getD, List.getElem?_eq_getElem hlen]
    simp
  rw [hget]
  unfold laneU
  have hlt : (a.toNat / 2 ^ (16 * lane)) % 65536 < 2 ^ 128 :=
    Nat.lt_trans (Nat.mod_lt _ (by decide)) (by decide)
  rw [Nat.mod_eq_of_lt hlt]

theorem satAddBV_8u_eq (x y : Nat) (hx : x < 256) (hy : y < 256) :
    laneSat 8 false x y = min 255 (x + y) := by
  unfold laneSat
  rw [satAddBV_unsigned (by decide)]
  simp [BitVec.toNat_ofNat, Nat.mod_eq_of_lt hx, Nat.mod_eq_of_lt hy]

theorem satSubBV_8u_eq (x y : Nat) (hx : x < 256) (hy : y < 256) :
    laneSatSub 8 false x y = x - y := by
  unfold laneSatSub satSubBV
  simp only [show ¬(8 = 0) by decide, ↓reduceIte, BitVec.toNat_sub,
    BitVec.toNat_ofNat, Nat.mod_eq_of_lt hx, Nat.mod_eq_of_lt hy]
  by_cases h : x < y
  · have hlt : x < (256 - y + x) % 256 := by omega
    rw [ite_eq_left hlt]
    simp; omega
  · have hge : ¬ x < (256 - y + x) % 256 := by omega
    rw [ite_eq_right hge]
    simp only [BitVec.toNat_sub, BitVec.toNat_ofNat, Nat.mod_eq_of_lt hx,
      Nat.mod_eq_of_lt hy]
    omega

theorem satAddBV_16u_eq (x y : Nat) (hx : x < 65536) (hy : y < 65536) :
    laneSat 16 false x y = min 65535 (x + y) := by
  unfold laneSat
  rw [satAddBV_unsigned (by decide)]
  simp [BitVec.toNat_ofNat, Nat.mod_eq_of_lt hx, Nat.mod_eq_of_lt hy]

theorem satSubBV_16u_eq (x y : Nat) (hx : x < 65536) (hy : y < 65536) :
    laneSatSub 16 false x y = x - y := by
  unfold laneSatSub satSubBV
  simp only [show ¬(16 = 0) by decide, ↓reduceIte, BitVec.toNat_sub,
    BitVec.toNat_ofNat, Nat.mod_eq_of_lt hx, Nat.mod_eq_of_lt hy]
  by_cases h : x < y
  · have hlt : x < (65536 - y + x) % 65536 := by omega
    rw [ite_eq_left hlt]
    simp; omega
  · have hge : ¬ x < (65536 - y + x) % 65536 := by omega
    rw [ite_eq_right hge]
    simp only [BitVec.toNat_sub, BitVec.toNat_ofNat, Nat.mod_eq_of_lt hx,
      Nat.mod_eq_of_lt hy]
    omega

theorem bv_msb_eq_ge {w : Nat} (_hw : 0 < w) (v : BitVec w) :
    v.msb = decide (2 ^ (w - 1) ≤ v.toNat) :=
  BitVec.msb_eq_decide v

theorem satAddBV_8s_eq (x y : Nat) (hx : x < 256) (hy : y < 256) :
    laneSat 8 true x y =
      ((max (-128 : Int) (min (127 : Int) (sNat 8 x + sNat 8 y))) % 256).toNat := by
  unfold laneSat satAddBV sNat
  simp only [show ¬(8 = 0) by decide, ↓reduceIte,
    bv_msb_eq_ge (w := 8) (by decide), BitVec.toNat_add, BitVec.toNat_ofNat,
    Nat.mod_eq_of_lt hx, Nat.mod_eq_of_lt hy,
    show 2 ^ (8 - 1) = 128 by decide, show (2 : Nat) ^ 8 = 256 by decide]
  by_cases h1 : x < 128 <;> by_cases h2 : y < 128 <;>
    by_cases h3 : (x + y) % 256 < 128
  all_goals
    have d1 : decide (128 ≤ x) = !decide (x < 128) := by
      cases h : decide (128 ≤ x) <;> simp at h ⊢ <;> omega
    have d2 : decide (128 ≤ y) = !decide (y < 128) := by
      cases h : decide (128 ≤ y) <;> simp at h ⊢ <;> omega
    have d3 : decide (128 ≤ (x + y) % 256) = !decide ((x + y) % 256 < 128) := by
      cases h : decide (128 ≤ (x + y) % 256) <;> simp at h ⊢ <;> omega
    simp [h1, h2, h3, d1, d2, d3, BitVec.toNat_add, BitVec.toNat_ofNat,
      Nat.mod_eq_of_lt hx, Nat.mod_eq_of_lt hy] <;> try omega

theorem satSubBV_8s_eq (x y : Nat) (hx : x < 256) (hy : y < 256) :
    laneSatSub 8 true x y =
      ((max (-128 : Int) (min (127 : Int) (sNat 8 x - sNat 8 y))) % 256).toNat := by
  unfold laneSatSub satSubBV sNat
  simp only [show ¬(8 = 0) by decide, ↓reduceIte,
    bv_msb_eq_ge (w := 8) (by decide), BitVec.toNat_sub, BitVec.toNat_ofNat,
    Nat.mod_eq_of_lt hx, Nat.mod_eq_of_lt hy,
    show 2 ^ (8 - 1) = 128 by decide, show (2 : Nat) ^ 8 = 256 by decide]
  by_cases h1 : x < 128 <;> by_cases h2 : y < 128 <;>
    by_cases h3 : (256 - y + x) % 256 < 128
  all_goals
    have d1 : decide (128 ≤ x) = !decide (x < 128) := by
      cases h : decide (128 ≤ x) <;> simp at h ⊢ <;> omega
    have d2 : decide (128 ≤ y) = !decide (y < 128) := by
      cases h : decide (128 ≤ y) <;> simp at h ⊢ <;> omega
    have d3 : decide (128 ≤ (256 - y + x) % 256) = !decide ((256 - y + x) % 256 < 128) := by
      cases h : decide (128 ≤ (256 - y + x) % 256) <;> simp at h ⊢ <;> omega
    simp [h1, h2, h3, d1, d2, d3, BitVec.toNat_sub, BitVec.toNat_ofNat,
      Nat.mod_eq_of_lt hx, Nat.mod_eq_of_lt hy] <;> try omega

theorem satAddBV_16s_eq (x y : Nat) (hx : x < 65536) (hy : y < 65536) :
    laneSat 16 true x y =
      ((max (-32768 : Int) (min (32767 : Int) (sNat 16 x + sNat 16 y))) % 65536).toNat := by
  unfold laneSat satAddBV sNat
  simp only [show ¬(16 = 0) by decide, ↓reduceIte,
    bv_msb_eq_ge (w := 16) (by decide), BitVec.toNat_add, BitVec.toNat_ofNat,
    Nat.mod_eq_of_lt hx, Nat.mod_eq_of_lt hy,
    show 2 ^ (16 - 1) = 32768 by decide, show (2 : Nat) ^ 16 = 65536 by decide]
  by_cases h1 : x < 32768 <;> by_cases h2 : y < 32768 <;>
    by_cases h3 : (x + y) % 65536 < 32768
  all_goals
    have d1 : decide (32768 ≤ x) = !decide (x < 32768) := by
      cases h : decide (32768 ≤ x) <;> simp at h ⊢ <;> omega
    have d2 : decide (32768 ≤ y) = !decide (y < 32768) := by
      cases h : decide (32768 ≤ y) <;> simp at h ⊢ <;> omega
    have d3 : decide (32768 ≤ (x + y) % 65536) = !decide ((x + y) % 65536 < 32768) := by
      cases h : decide (32768 ≤ (x + y) % 65536) <;> simp at h ⊢ <;> omega
    simp [h1, h2, h3, d1, d2, d3, BitVec.toNat_add, BitVec.toNat_ofNat,
      Nat.mod_eq_of_lt hx, Nat.mod_eq_of_lt hy] <;> try omega

theorem satSubBV_16s_eq (x y : Nat) (hx : x < 65536) (hy : y < 65536) :
    laneSatSub 16 true x y =
      ((max (-32768 : Int) (min (32767 : Int) (sNat 16 x - sNat 16 y))) % 65536).toNat := by
  unfold laneSatSub satSubBV sNat
  simp only [show ¬(16 = 0) by decide, ↓reduceIte,
    bv_msb_eq_ge (w := 16) (by decide), BitVec.toNat_sub, BitVec.toNat_ofNat,
    Nat.mod_eq_of_lt hx, Nat.mod_eq_of_lt hy,
    show 2 ^ (16 - 1) = 32768 by decide, show (2 : Nat) ^ 16 = 65536 by decide]
  by_cases h1 : x < 32768 <;> by_cases h2 : y < 32768 <;>
    by_cases h3 : (65536 - y + x) % 65536 < 32768
  all_goals
    have d1 : decide (32768 ≤ x) = !decide (x < 32768) := by
      cases h : decide (32768 ≤ x) <;> simp at h ⊢ <;> omega
    have d2 : decide (32768 ≤ y) = !decide (y < 32768) := by
      cases h : decide (32768 ≤ y) <;> simp at h ⊢ <;> omega
    have d3 : decide (32768 ≤ (65536 - y + x) % 65536) = !decide ((65536 - y + x) % 65536 < 32768) := by
      cases h : decide (32768 ≤ (65536 - y + x) % 65536) <;> simp at h ⊢ <;> omega
    simp [h1, h2, h3, d1, d2, d3, BitVec.toNat_sub, BitVec.toNat_ofNat,
      Nat.mod_eq_of_lt hx, Nat.mod_eq_of_lt hy] <;> try omega

theorem evalLane_satAdd8_eq (a b : BitVec 128) :
    (evalLane .satAdd8 a b).1 =
      packLanes 8 16 (fun i =>
        ((max (-128 : Int) (min (127 : Int)
          (sLane 8 a i + sLane 8 b i))) % 256).toNat) := by
  simp only [evalLane, laneOp8, Bool.false_eq_true, ↓reduceIte, bytesOf128_eq_range]
  have hzip : List.map (fun p => laneSat 8 true p.1 p.2)
      (List.zipWith (fun x y => (x, y))
        ((List.range 16).map (fun i => laneU 8 a i))
        ((List.range 16).map (fun i => laneU 8 b i))) =
      (List.range 16).map (fun i =>
        ((max (-128 : Int) (min (127 : Int)
          (sLane 8 a i + sLane 8 b i))) % 256).toNat) := by
    apply List.ext_getElem
    · simp
    · intro i h1 h2
      simp only [List.getElem_map, List.getElem_zipWith, List.getElem_range]
      exact satAddBV_8s_eq _ _ (Nat.mod_lt _ (by decide)) (Nat.mod_lt _ (by decide))
  rw [hzip, packBytes128_eq_packLanes8]

theorem evalLane_satSub8_eq (a b : BitVec 128) :
    (evalLane .satSub8 a b).1 =
      packLanes 8 16 (fun i =>
        ((max (-128 : Int) (min (127 : Int)
          (sLane 8 a i - sLane 8 b i))) % 256).toNat) := by
  simp only [evalLane, laneOp8, ↓reduceIte, bytesOf128_eq_range]
  have hzip : List.map (fun p => laneSatSub 8 true p.1 p.2)
      (List.zipWith (fun x y => (x, y))
        ((List.range 16).map (fun i => laneU 8 a i))
        ((List.range 16).map (fun i => laneU 8 b i))) =
      (List.range 16).map (fun i =>
        ((max (-128 : Int) (min (127 : Int)
          (sLane 8 a i - sLane 8 b i))) % 256).toNat) := by
    apply List.ext_getElem
    · simp
    · intro i h1 h2
      simp only [List.getElem_map, List.getElem_zipWith, List.getElem_range]
      exact satSubBV_8s_eq _ _ (Nat.mod_lt _ (by decide)) (Nat.mod_lt _ (by decide))
  rw [hzip, packBytes128_eq_packLanes8]

theorem evalLane_satUAdd8_eq (a b : BitVec 128) :
    (evalLane .satUAdd8 a b).1 =
      packLanes 8 16 (fun i => min 255 (laneU 8 a i + laneU 8 b i)) := by
  simp only [evalLane, laneOp8, Bool.false_eq_true, ↓reduceIte, bytesOf128_eq_range]
  have hzip : List.map (fun p => laneSat 8 false p.1 p.2)
      (List.zipWith (fun x y => (x, y))
        ((List.range 16).map (fun i => laneU 8 a i))
        ((List.range 16).map (fun i => laneU 8 b i))) =
      (List.range 16).map (fun i => min 255 (laneU 8 a i + laneU 8 b i)) := by
    apply List.ext_getElem
    · simp
    · intro i h1 h2
      simp only [List.getElem_map, List.getElem_zipWith, List.getElem_range]
      exact satAddBV_8u_eq _ _ (Nat.mod_lt _ (by decide)) (Nat.mod_lt _ (by decide))
  rw [hzip, packBytes128_eq_packLanes8]

theorem evalLane_satUSub8_eq (a b : BitVec 128) :
    (evalLane .satUSub8 a b).1 =
      packLanes 8 16 (fun i => laneU 8 a i - laneU 8 b i) := by
  simp only [evalLane, laneOp8, ↓reduceIte, bytesOf128_eq_range]
  have hzip : List.map (fun p => laneSatSub 8 false p.1 p.2)
      (List.zipWith (fun x y => (x, y))
        ((List.range 16).map (fun i => laneU 8 a i))
        ((List.range 16).map (fun i => laneU 8 b i))) =
      (List.range 16).map (fun i => laneU 8 a i - laneU 8 b i) := by
    apply List.ext_getElem
    · simp
    · intro i h1 h2
      simp only [List.getElem_map, List.getElem_zipWith, List.getElem_range]
      exact satSubBV_8u_eq _ _ (Nat.mod_lt _ (by decide)) (Nat.mod_lt _ (by decide))
  rw [hzip, packBytes128_eq_packLanes8]

theorem evalLane_satAdd16_eq (a b : BitVec 128) :
    (evalLane .satAdd16 a b).1 =
      packLanes 16 8 (fun i =>
        ((max (-32768 : Int) (min (32767 : Int)
          (sLane 16 a i + sLane 16 b i))) % 65536).toNat) := by
  simp only [evalLane, laneOp16, Bool.false_eq_true, ↓reduceIte, lanes16Of128_eq_range]
  have hzip : List.map (fun p => laneSat 16 true p.1 p.2)
      (List.zipWith (fun x y => (x, y))
        ((List.range 8).map (fun i => laneU 16 a i))
        ((List.range 8).map (fun i => laneU 16 b i))) =
      (List.range 8).map (fun i =>
        ((max (-32768 : Int) (min (32767 : Int)
          (sLane 16 a i + sLane 16 b i))) % 65536).toNat) := by
    apply List.ext_getElem
    · simp
    · intro i h1 h2
      simp only [List.getElem_map, List.getElem_zipWith, List.getElem_range]
      exact satAddBV_16s_eq _ _ (Nat.mod_lt _ (by decide)) (Nat.mod_lt _ (by decide))
  rw [hzip, packLanes16_eq_packLanes16]
  intro i _
  have hm := Int.emod_lt_of_pos (max (-32768 : Int) (min (32767 : Int)
    (sLane 16 a i + sLane 16 b i))) (by decide : (0 : Int) < 65536)
  have hm0 := Int.emod_nonneg (max (-32768 : Int) (min (32767 : Int)
    (sLane 16 a i + sLane 16 b i))) (by decide : (65536 : Int) ≠ 0)
  omega

theorem evalLane_satSub16_eq (a b : BitVec 128) :
    (evalLane .satSub16 a b).1 =
      packLanes 16 8 (fun i =>
        ((max (-32768 : Int) (min (32767 : Int)
          (sLane 16 a i - sLane 16 b i))) % 65536).toNat) := by
  simp only [evalLane, laneOp16, ↓reduceIte, lanes16Of128_eq_range]
  have hzip : List.map (fun p => laneSatSub 16 true p.1 p.2)
      (List.zipWith (fun x y => (x, y))
        ((List.range 8).map (fun i => laneU 16 a i))
        ((List.range 8).map (fun i => laneU 16 b i))) =
      (List.range 8).map (fun i =>
        ((max (-32768 : Int) (min (32767 : Int)
          (sLane 16 a i - sLane 16 b i))) % 65536).toNat) := by
    apply List.ext_getElem
    · simp
    · intro i h1 h2
      simp only [List.getElem_map, List.getElem_zipWith, List.getElem_range]
      exact satSubBV_16s_eq _ _ (Nat.mod_lt _ (by decide)) (Nat.mod_lt _ (by decide))
  rw [hzip, packLanes16_eq_packLanes16]
  intro i _
  have hm := Int.emod_lt_of_pos (max (-32768 : Int) (min (32767 : Int)
    (sLane 16 a i - sLane 16 b i))) (by decide : (0 : Int) < 65536)
  have hm0 := Int.emod_nonneg (max (-32768 : Int) (min (32767 : Int)
    (sLane 16 a i - sLane 16 b i))) (by decide : (65536 : Int) ≠ 0)
  omega

theorem evalLane_satUAdd16_eq (a b : BitVec 128) :
    (evalLane .satUAdd16 a b).1 =
      packLanes 16 8 (fun i => min 65535 (laneU 16 a i + laneU 16 b i)) := by
  simp only [evalLane, laneOp16, Bool.false_eq_true, ↓reduceIte, lanes16Of128_eq_range]
  have hzip : List.map (fun p => laneSat 16 false p.1 p.2)
      (List.zipWith (fun x y => (x, y))
        ((List.range 8).map (fun i => laneU 16 a i))
        ((List.range 8).map (fun i => laneU 16 b i))) =
      (List.range 8).map (fun i => min 65535 (laneU 16 a i + laneU 16 b i)) := by
    apply List.ext_getElem
    · simp
    · intro i h1 h2
      simp only [List.getElem_map, List.getElem_zipWith, List.getElem_range]
      exact satAddBV_16u_eq _ _ (Nat.mod_lt _ (by decide)) (Nat.mod_lt _ (by decide))
  rw [hzip, packLanes16_eq_packLanes16]
  intro i _; omega

theorem evalLane_satUSub16_eq (a b : BitVec 128) :
    (evalLane .satUSub16 a b).1 =
      packLanes 16 8 (fun i => laneU 16 a i - laneU 16 b i) := by
  simp only [evalLane, laneOp16, ↓reduceIte, lanes16Of128_eq_range]
  have hzip : List.map (fun p => laneSatSub 16 false p.1 p.2)
      (List.zipWith (fun x y => (x, y))
        ((List.range 8).map (fun i => laneU 16 a i))
        ((List.range 8).map (fun i => laneU 16 b i))) =
      (List.range 8).map (fun i => laneU 16 a i - laneU 16 b i) := by
    apply List.ext_getElem
    · simp
    · intro i h1 h2
      simp only [List.getElem_map, List.getElem_zipWith, List.getElem_range]
      exact satSubBV_16u_eq _ _ (Nat.mod_lt _ (by decide)) (Nat.mod_lt _ (by decide))
  rw [hzip, packLanes16_eq_packLanes16]
  intro i _
  have hlt : laneU 16 a i < 65536 := Nat.mod_lt _ (by decide)
  omega

/-! ## 6. Scalar bitwise/shift/cmp correspondences & `wasmStep` lemmas -/

theorem s32_injective (a b : BitVec 32) (h : WVal.s32 a = WVal.s32 b) : a = b := by
  unfold WVal.s32 at h
  have ha := a.isLt; have hb := b.isLt
  apply BitVec.eq_of_toNat_eq
  by_cases h1 : a.toNat < 2 ^ 31 <;> by_cases h2 : b.toNat < 2 ^ 31 <;>
    simp [h1, h2] at h <;> omega

theorem s64_injective (a b : BitVec 64) (h : WVal.s64 a = WVal.s64 b) : a = b := by
  unfold WVal.s64 at h
  have ha := a.isLt; have hb := b.isLt
  apply BitVec.eq_of_toNat_eq
  by_cases h1 : a.toNat < 2 ^ 63 <;> by_cases h2 : b.toNat < 2 ^ 63 <;>
    simp [h1, h2] at h <;> omega

theorem toIntOf_i64_widen (a : BitVec 64) :
    Val.toIntOf .i64 (BitVec.ofNat 128 a.toNat) = WVal.s64 a := by
  have ha : a.toNat < 2 ^ 64 := a.isLt
  have ha128 : a.toNat < 2 ^ 128 := by omega
  unfold Val.toIntOf Val.toSigned Val.maskToWidth WVal.s64
  simp only [Ty.isSigned, Ty.scalarWidth, ↓reduceIte, BitVec.toNat_ofNat,
    Nat.mod_eq_of_lt ha128, Nat.mod_eq_of_lt ha]
  rfl

theorem evalBinop_i32_band (a b : BitVec 32) :
    BitVec.ofNat 32 (evalBinop .i32 .band (BitVec.ofNat 128 a.toNat) (BitVec.ofNat 128 b.toNat)).1.toNat =
      a &&& b := by
  apply BitVec.eq_of_toNat_eq
  have ha := a.isLt; have hb := b.isLt
  have h1 : (a.toNat &&& b.toNat) < 2 ^ 32 := Nat.and_lt_two_pow a.toNat hb
  simp [evalBinop, Val.maskToWidth, Ty.scalarWidth,
    Nat.mod_eq_of_lt (by omega : a.toNat < 2 ^ 128),
    Nat.mod_eq_of_lt (by omega : b.toNat < 2 ^ 128),
    Nat.mod_eq_of_lt h1, Nat.mod_eq_of_lt (by omega : (a.toNat &&& b.toNat) < 2 ^ 128)]

theorem evalBinop_i32_bor (a b : BitVec 32) :
    BitVec.ofNat 32 (evalBinop .i32 .bor (BitVec.ofNat 128 a.toNat) (BitVec.ofNat 128 b.toNat)).1.toNat =
      a ||| b := by
  apply BitVec.eq_of_toNat_eq
  have ha := a.isLt; have hb := b.isLt
  have h1 : (a.toNat ||| b.toNat) < 2 ^ 32 := Nat.or_lt_two_pow ha hb
  simp [evalBinop, Val.maskToWidth, Ty.scalarWidth,
    Nat.mod_eq_of_lt (by omega : a.toNat < 2 ^ 128),
    Nat.mod_eq_of_lt (by omega : b.toNat < 2 ^ 128),
    Nat.mod_eq_of_lt h1, Nat.mod_eq_of_lt (by omega : (a.toNat ||| b.toNat) < 2 ^ 128)]

theorem evalBinop_i32_bxor (a b : BitVec 32) :
    BitVec.ofNat 32 (evalBinop .i32 .bxor (BitVec.ofNat 128 a.toNat) (BitVec.ofNat 128 b.toNat)).1.toNat =
      a ^^^ b := by
  apply BitVec.eq_of_toNat_eq
  have ha := a.isLt; have hb := b.isLt
  have h1 : (a.toNat ^^^ b.toNat) < 2 ^ 32 := Nat.xor_lt_two_pow ha hb
  simp [evalBinop, Val.maskToWidth, Ty.scalarWidth,
    Nat.mod_eq_of_lt (by omega : a.toNat < 2 ^ 128),
    Nat.mod_eq_of_lt (by omega : b.toNat < 2 ^ 128),
    Nat.mod_eq_of_lt h1, Nat.mod_eq_of_lt (by omega : (a.toNat ^^^ b.toNat) < 2 ^ 128)]

theorem evalBinop_i32_shl (a b : BitVec 32) :
    BitVec.ofNat 32 (evalBinop .i32 .shl (BitVec.ofNat 128 a.toNat) (BitVec.ofNat 128 b.toNat)).1.toNat =
      a <<< (b.toNat % 32) := by
  apply BitVec.eq_of_toNat_eq
  have ha := a.isLt; have hb := b.isLt
  simp only [evalBinop, Val.maskToWidth, Ty.scalarWidth, BitVec.toNat_ofNat,
    BitVec.toNat_shiftLeft, Nat.shiftLeft_eq, show max 32 1 = 32 by decide,
    Nat.mod_eq_of_lt (by omega : a.toNat < 2 ^ 128),
    Nat.mod_eq_of_lt (by omega : b.toNat < 2 ^ 128)]
  have hmod1 : (a.toNat * 2 ^ (b.toNat % 32)) % 2 ^ 128 % 2 ^ 32 =
      (a.toNat * 2 ^ (b.toNat % 32)) % 2 ^ 32 := by
    have hdvd : (2 ^ 32 : Nat) ∣ 2 ^ 128 := Nat.pow_dvd_pow 2 (by decide)
    exact Nat.mod_mod_of_dvd _ hdvd
  rw [hmod1, Nat.mod_eq_of_lt (Nat.lt_trans (Nat.mod_lt _ (by decide)) (by decide : 2 ^ 32 < 2 ^ 128)),
    Nat.mod_mod]

theorem int_ediv_pow_range (B a : Int) (k : Nat) (hB : 0 < B)
    (hlo : -B ≤ a) (hhi : a < B) : -B ≤ a / (2 ^ k : Int) ∧ a / (2 ^ k : Int) < B := by
  have hp : (1 : Int) ≤ 2 ^ k := by
    have := @Nat.one_le_two_pow k; exact_mod_cast this
  have hpos : (0 : Int) < 2 ^ k := by omega
  have hmul : (2 ^ k : Int) * (a / (2 ^ k : Int)) + a % (2 ^ k : Int) = a :=
    Int.mul_ediv_add_emod a (2 ^ k : Int)
  have hrem0 : 0 ≤ a % (2 ^ k : Int) := Int.emod_nonneg a (by omega)
  have hrem1 : a % (2 ^ k : Int) < 2 ^ k := Int.emod_lt_of_pos a hpos
  constructor
  · by_cases hle : -B ≤ a / (2 ^ k : Int)
    · exact hle
    · exfalso
      have h1 : a / (2 ^ k : Int) ≤ -B - 1 := by omega
      have h2 : (2 ^ k : Int) * (a / (2 ^ k : Int)) ≤ (2 ^ k : Int) * (-B - 1) :=
        Int.mul_le_mul_of_nonneg_left h1 (by omega)
      have h3 : (2 ^ k : Int) * (-B - 1) ≤ -B - (2 ^ k : Int) := by
        have : (2 ^ k - 1 : Int) * B ≥ 0 := Int.mul_nonneg (by omega) (by omega)
        have hmul2 : (2 ^ k : Int) * (-B - 1) = -((2 ^ k - 1) * B) - B - 2 ^ k := by
          rw [Int.mul_sub, Int.sub_mul, Int.mul_neg, Int.mul_one, Int.one_mul]; omega
        omega
      omega
  · by_cases hlt : a / (2 ^ k : Int) < B
    · exact hlt
    · exfalso
      have hge : B ≤ a / (2 ^ k : Int) := by omega
      have h2 : (2 ^ k : Int) * B ≤ (2 ^ k : Int) * (a / (2 ^ k : Int)) :=
        Int.mul_le_mul_of_nonneg_left hge (by omega)
      have h3 : B ≤ (2 ^ k : Int) * B := by
        have : (2 ^ k - 1 : Int) * B ≥ 0 := Int.mul_nonneg (by omega) (by omega)
        have hmul2 : (2 ^ k : Int) * B = (2 ^ k - 1) * B + B := by
          rw [Int.sub_mul, Int.one_mul]; omega
        omega
      omega

theorem evalBinop_i32_shr (a b : BitVec 32) :
    BitVec.ofNat 32 (evalBinop .i32 .shr (BitVec.ofNat 128 a.toNat) (BitVec.ofNat 128 b.toNat)).1.toNat =
      BitVec.ofInt 32 (WVal.s32 a / 2 ^ (b.toNat % 32)) := by
  have ha := a.isLt; have hb := b.isLt
  have hsr := s32_range a
  have hrg := int_ediv_pow_range (2 ^ 31) (WVal.s32 a) (b.toNat % 32) (by decide) hsr.1 hsr.2
  simp only [evalBinop, Ty.isSigned, Ty.scalarWidth, ↓reduceIte,
    s32_toIntOf_i32, BitVec.toNat_ofNat, Nat.mod_eq_of_lt (by omega : b.toNat < 2 ^ 128),
    show max 32 1 = 32 by decide]
  unfold clampPack
  simp only [show ¬(32 = 0) by decide, ↓reduceIte]
  have hshift : WVal.s32 a >>> (b.toNat % 32) = WVal.s32 a / (2 ^ (b.toNat % 32) : Int) := by
    rw [Int.shiftRight_eq_div_pow]; rfl
  have hclamp : max (-(2 ^ 31 : Int)) (min (2 ^ 31 - 1 : Int)
      (WVal.s32 a / (2 ^ (b.toNat % 32) : Int))) = WVal.s32 a / (2 ^ (b.toNat % 32) : Int) := by
    omega
  rw [hshift, show (2 ^ (32 - 1) : Int) = 2 ^ 31 by decide, hclamp]
  apply BitVec.eq_of_toNat_eq
  have hlt : (BitVec.ofInt 32 (WVal.s32 a / (2 ^ (b.toNat % 32) : Int))).toNat < 2 ^ 32 :=
    (BitVec.ofInt 32 _).isLt
  have hlt128 : (BitVec.ofInt 32 (WVal.s32 a / (2 ^ (b.toNat % 32) : Int))).toNat < 2 ^ 128 := by
    omega
  simp only [BitVec.toNat_ofNat, Nat.mod_eq_of_lt hlt128, Nat.mod_eq_of_lt hlt]

theorem evalBinop_i32_eq (a b : BitVec 32) :
    BitVec.ofNat 32 (evalBinop .i32 .eq (BitVec.ofNat 128 a.toNat) (BitVec.ofNat 128 b.toNat)).1.toNat =
      if a = b then 1 else 0 := by
  simp only [evalBinop, s32_toIntOf_i32]
  by_cases h : a = b
  · subst h; simp
  · have hne : WVal.s32 a ≠ WVal.s32 b := fun heq => h (s32_injective a b heq)
    simp [h, hne]

theorem evalBinop_i32_ne (a b : BitVec 32) :
    BitVec.ofNat 32 (evalBinop .i32 .ne (BitVec.ofNat 128 a.toNat) (BitVec.ofNat 128 b.toNat)).1.toNat =
      if a ≠ b then 1 else 0 := by
  simp only [evalBinop, s32_toIntOf_i32]
  by_cases h : a = b
  · subst h; simp
  · have hne : WVal.s32 a ≠ WVal.s32 b := fun heq => h (s32_injective a b heq)
    simp [h, hne]

theorem evalBinop_i32_lt (a b : BitVec 32) :
    BitVec.ofNat 32 (evalBinop .i32 .lt (BitVec.ofNat 128 a.toNat) (BitVec.ofNat 128 b.toNat)).1.toNat =
      if WVal.s32 a < WVal.s32 b then 1 else 0 := by
  simp only [evalBinop, s32_toIntOf_i32]
  by_cases h : WVal.s32 a < WVal.s32 b <;> simp [h]

theorem evalBinop_i32_gt (a b : BitVec 32) :
    BitVec.ofNat 32 (evalBinop .i32 .gt (BitVec.ofNat 128 a.toNat) (BitVec.ofNat 128 b.toNat)).1.toNat =
      if WVal.s32 a > WVal.s32 b then 1 else 0 := by
  simp only [evalBinop, s32_toIntOf_i32]
  by_cases h : WVal.s32 a > WVal.s32 b <;> simp [h]

theorem evalBinop_i32_le (a b : BitVec 32) :
    BitVec.ofNat 32 (evalBinop .i32 .le (BitVec.ofNat 128 a.toNat) (BitVec.ofNat 128 b.toNat)).1.toNat =
      if WVal.s32 a ≤ WVal.s32 b then 1 else 0 := by
  simp only [evalBinop, s32_toIntOf_i32]
  by_cases h : WVal.s32 a ≤ WVal.s32 b <;> simp [h]

theorem evalBinop_i32_ge (a b : BitVec 32) :
    BitVec.ofNat 32 (evalBinop .i32 .ge (BitVec.ofNat 128 a.toNat) (BitVec.ofNat 128 b.toNat)).1.toNat =
      if WVal.s32 a ≥ WVal.s32 b then 1 else 0 := by
  simp only [evalBinop, s32_toIntOf_i32]
  by_cases h : WVal.s32 a ≥ WVal.s32 b <;> simp [h]

theorem evalUnop_i32_bnot (a : BitVec 32) :
    BitVec.ofNat 32 (evalUnop .i32 .bnot (BitVec.ofNat 128 a.toNat)).1.toNat =
      a ^^^ BitVec.ofNat 32 (2 ^ 32 - 1) := by
  apply BitVec.eq_of_toNat_eq
  have ha := a.isLt
  have h1 : (~~~BitVec.ofNat 128 a.toNat).toNat % 2 ^ 32 = (2 ^ 32 - 1) - a.toNat := by
    rw [BitVec.toNat_not, BitVec.toNat_ofNat, Nat.mod_eq_of_lt (by omega : a.toNat < 2 ^ 128)]
    omega
  have h2 : (a ^^^ BitVec.ofNat 32 (2 ^ 32 - 1)).toNat = (2 ^ 32 - 1) - a.toNat := by
    have hall : BitVec.ofNat 32 (2 ^ 32 - 1) = BitVec.allOnes 32 := rfl
    rw [hall, BitVec.xor_allOnes, BitVec.toNat_not]
  simp only [evalUnop, Val.maskToWidth, Ty.scalarWidth, BitVec.toNat_ofNat]
  rw [h1, h2, Nat.mod_eq_of_lt (by omega : 2 ^ 32 - 1 - a.toNat < 2 ^ 128),
    Nat.mod_eq_of_lt (by omega : 2 ^ 32 - 1 - a.toNat < 2 ^ 32)]

theorem evalUnop_i32_lnot (a : BitVec 32) :
    BitVec.ofNat 32 (evalUnop .i32 .lnot (BitVec.ofNat 128 a.toNat)).1.toNat =
      if a = 0 then 1 else 0 := by
  have ha := a.isLt
  have hm : Val.maskToWidth 32 (BitVec.ofNat 128 a.toNat) = BitVec.ofNat 128 a.toNat := by
    apply BitVec.eq_of_toNat_eq
    simp [Val.maskToWidth, Nat.mod_eq_of_lt (by omega : a.toNat < 2 ^ 128), Nat.mod_eq_of_lt ha]
  simp only [evalUnop, Ty.scalarWidth, hm]
  by_cases h : a = 0
  · subst h; simp
  · have hne : BitVec.ofNat 128 a.toNat ≠ 0 := by
      intro heq
      have ht := congrArg BitVec.toNat heq
      simp [Nat.mod_eq_of_lt (by omega : a.toNat < 2 ^ 128)] at ht
      exact h (BitVec.eq_of_toNat_eq ht)
    rw [ite_eq_right h, ite_eq_right hne]
    rfl

theorem evalBinop_i64_band (a b : BitVec 64) :
    BitVec.ofNat 64 (evalBinop .i64 .band (BitVec.ofNat 128 a.toNat) (BitVec.ofNat 128 b.toNat)).1.toNat =
      a &&& b := by
  apply BitVec.eq_of_toNat_eq
  have ha := a.isLt; have hb := b.isLt
  have h1 : (a.toNat &&& b.toNat) < 2 ^ 64 := Nat.and_lt_two_pow a.toNat hb
  simp [evalBinop, Val.maskToWidth, Ty.scalarWidth,
    Nat.mod_eq_of_lt (by omega : a.toNat < 2 ^ 128),
    Nat.mod_eq_of_lt (by omega : b.toNat < 2 ^ 128),
    Nat.mod_eq_of_lt h1, Nat.mod_eq_of_lt (by omega : (a.toNat &&& b.toNat) < 2 ^ 128)]

theorem evalBinop_i64_bor (a b : BitVec 64) :
    BitVec.ofNat 64 (evalBinop .i64 .bor (BitVec.ofNat 128 a.toNat) (BitVec.ofNat 128 b.toNat)).1.toNat =
      a ||| b := by
  apply BitVec.eq_of_toNat_eq
  have ha := a.isLt; have hb := b.isLt
  have h1 : (a.toNat ||| b.toNat) < 2 ^ 64 := Nat.or_lt_two_pow ha hb
  simp [evalBinop, Val.maskToWidth, Ty.scalarWidth,
    Nat.mod_eq_of_lt (by omega : a.toNat < 2 ^ 128),
    Nat.mod_eq_of_lt (by omega : b.toNat < 2 ^ 128),
    Nat.mod_eq_of_lt h1, Nat.mod_eq_of_lt (by omega : (a.toNat ||| b.toNat) < 2 ^ 128)]

theorem evalBinop_i64_bxor (a b : BitVec 64) :
    BitVec.ofNat 64 (evalBinop .i64 .bxor (BitVec.ofNat 128 a.toNat) (BitVec.ofNat 128 b.toNat)).1.toNat =
      a ^^^ b := by
  apply BitVec.eq_of_toNat_eq
  have ha := a.isLt; have hb := b.isLt
  have h1 : (a.toNat ^^^ b.toNat) < 2 ^ 64 := Nat.xor_lt_two_pow ha hb
  simp [evalBinop, Val.maskToWidth, Ty.scalarWidth,
    Nat.mod_eq_of_lt (by omega : a.toNat < 2 ^ 128),
    Nat.mod_eq_of_lt (by omega : b.toNat < 2 ^ 128),
    Nat.mod_eq_of_lt h1, Nat.mod_eq_of_lt (by omega : (a.toNat ^^^ b.toNat) < 2 ^ 128)]

theorem evalBinop_i64_shl (a b : BitVec 64) :
    BitVec.ofNat 64 (evalBinop .i64 .shl (BitVec.ofNat 128 a.toNat) (BitVec.ofNat 128 b.toNat)).1.toNat =
      a <<< (b.toNat % 64) := by
  apply BitVec.eq_of_toNat_eq
  have ha := a.isLt; have hb := b.isLt
  simp only [evalBinop, Val.maskToWidth, Ty.scalarWidth, BitVec.toNat_ofNat,
    BitVec.toNat_shiftLeft, Nat.shiftLeft_eq, show max 64 1 = 64 by decide,
    Nat.mod_eq_of_lt (by omega : a.toNat < 2 ^ 128),
    Nat.mod_eq_of_lt (by omega : b.toNat < 2 ^ 128)]
  have hmod1 : (a.toNat * 2 ^ (b.toNat % 64)) % 2 ^ 128 % 2 ^ 64 =
      (a.toNat * 2 ^ (b.toNat % 64)) % 2 ^ 64 := by
    have hdvd : (2 ^ 64 : Nat) ∣ 2 ^ 128 := Nat.pow_dvd_pow 2 (by decide)
    exact Nat.mod_mod_of_dvd _ hdvd
  rw [hmod1, Nat.mod_eq_of_lt (Nat.lt_trans (Nat.mod_lt _ (by decide)) (by decide : 2 ^ 64 < 2 ^ 128)),
    Nat.mod_mod]

theorem evalBinop_i64_shr (a b : BitVec 64) :
    BitVec.ofNat 64 (evalBinop .i64 .shr (BitVec.ofNat 128 a.toNat) (BitVec.ofNat 128 b.toNat)).1.toNat =
      BitVec.ofInt 64 (WVal.s64 a / 2 ^ (b.toNat % 64)) := by
  have ha := a.isLt; have hb := b.isLt
  have hsr := s64_range a
  have hrg := int_ediv_pow_range (2 ^ 63) (WVal.s64 a) (b.toNat % 64) (by decide) hsr.1 hsr.2
  simp only [evalBinop, Ty.isSigned, Ty.scalarWidth, ↓reduceIte,
    toIntOf_i64_widen, BitVec.toNat_ofNat, Nat.mod_eq_of_lt (by omega : b.toNat < 2 ^ 128),
    show max 64 1 = 64 by decide]
  unfold clampPack
  simp only [show ¬(64 = 0) by decide, ↓reduceIte]
  have hshift : WVal.s64 a >>> (b.toNat % 64) = WVal.s64 a / (2 ^ (b.toNat % 64) : Int) := by
    rw [Int.shiftRight_eq_div_pow]; rfl
  have hclamp : max (-(2 ^ 63 : Int)) (min (2 ^ 63 - 1 : Int)
      (WVal.s64 a / (2 ^ (b.toNat % 64) : Int))) = WVal.s64 a / (2 ^ (b.toNat % 64) : Int) := by
    omega
  rw [hshift, show (2 ^ (64 - 1) : Int) = 2 ^ 63 by decide, hclamp]
  apply BitVec.eq_of_toNat_eq
  have hlt : (BitVec.ofInt 64 (WVal.s64 a / (2 ^ (b.toNat % 64) : Int))).toNat < 2 ^ 64 :=
    (BitVec.ofInt 64 _).isLt
  have hlt128 : (BitVec.ofInt 64 (WVal.s64 a / (2 ^ (b.toNat % 64) : Int))).toNat < 2 ^ 128 := by
    omega
  simp only [BitVec.toNat_ofNat, Nat.mod_eq_of_lt hlt128, Nat.mod_eq_of_lt hlt]

theorem evalUnop_i64_bnot (a : BitVec 64) :
    BitVec.ofNat 64 (evalUnop .i64 .bnot (BitVec.ofNat 128 a.toNat)).1.toNat =
      a ^^^ BitVec.allOnes 64 := by
  apply BitVec.eq_of_toNat_eq
  have ha := a.isLt
  have h1 : (~~~BitVec.ofNat 128 a.toNat).toNat % 2 ^ 64 = (2 ^ 64 - 1) - a.toNat := by
    rw [BitVec.toNat_not, BitVec.toNat_ofNat, Nat.mod_eq_of_lt (by omega : a.toNat < 2 ^ 128)]
    omega
  have h2 : (a ^^^ BitVec.allOnes 64).toNat = (2 ^ 64 - 1) - a.toNat := by
    rw [BitVec.xor_allOnes, BitVec.toNat_not]
  simp only [evalUnop, Val.maskToWidth, Ty.scalarWidth, BitVec.toNat_ofNat]
  rw [h1, h2, Nat.mod_eq_of_lt (by omega : 2 ^ 64 - 1 - a.toNat < 2 ^ 128),
    Nat.mod_eq_of_lt (by omega : 2 ^ 64 - 1 - a.toNat < 2 ^ 64)]

theorem evalUnop_i64_lnot (a : BitVec 64) :
    BitVec.ofNat 32 (evalUnop .i64 .lnot (BitVec.ofNat 128 a.toNat)).1.toNat =
      if a = 0 then 1 else 0 := by
  have ha := a.isLt
  have hm : Val.maskToWidth 64 (BitVec.ofNat 128 a.toNat) = BitVec.ofNat 128 a.toNat := by
    apply BitVec.eq_of_toNat_eq
    simp [Val.maskToWidth, Nat.mod_eq_of_lt (by omega : a.toNat < 2 ^ 128), Nat.mod_eq_of_lt ha]
  simp only [evalUnop, Ty.scalarWidth, hm]
  by_cases h : a = 0
  · subst h; simp
  · have hne : BitVec.ofNat 128 a.toNat ≠ 0 := by
      intro heq
      have ht := congrArg BitVec.toNat heq
      simp [Nat.mod_eq_of_lt (by omega : a.toNat < 2 ^ 128)] at ht
      exact h (BitVec.eq_of_toNat_eq ht)
    rw [ite_eq_right h, ite_eq_right hne]
    rfl

/-! ### Compact `popN` & `wasmStep` helpers -/

theorem popN_1 (s : List WVal) (a : WVal) :
    popN 1 (s ++ [a]) = some ([a], s) := by
  unfold popN
  simp only [List.length_append, List.length_singleton, Nat.le_add_left,
    ↓reduceIte, Nat.add_sub_cancel, List.drop_left, List.take_left]

theorem popN_2 (s : List WVal) (a b : WVal) :
    popN 2 (s ++ [a, b]) = some ([a, b], s) := by
  unfold popN
  have hlen : (s ++ [a, b]).length = s.length + 2 := by simp
  rw [hlen, ite_eq_left (by omega), Nat.add_sub_cancel]
  have hd : (s ++ [a, b]).drop s.length = [a, b] := List.drop_left
  have ht : (s ++ [a, b]).take s.length = s := List.take_left
  rw [hd, ht]

theorem popN_3 (s : List WVal) (a b c : WVal) :
    popN 3 (s ++ [a, b, c]) = some ([a, b, c], s) := by
  unfold popN
  have hlen : (s ++ [a, b, c]).length = s.length + 3 := by simp
  rw [hlen, ite_eq_left (by omega), Nat.add_sub_cancel]
  have hd : (s ++ [a, b, c]).drop s.length = [a, b, c] := List.drop_left
  have ht : (s ++ [a, b, c]).take s.length = s := List.take_left
  rw [hd, ht]

theorem popN_0 (s : List WVal) :
    popN 0 s = some ([], s) := by
  unfold popN
  simp

end WrelaSpec
