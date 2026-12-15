/- Whole segments written by the observation maps. The statement about
   bytes includes all padding and is independent of the initial contents. -/
import WrelaVerify.ObserveSpectral

namespace WrelaVerify.Optics
open WrelaIR WrelaLang WrelaCore

def raw (m : Mem) (s : Segment) := byteList (getSeg m s)

def slot (s : Segment) (i : Nat) : ByteSpan := ⟨s,i*4,4⟩

def word (v : Int) : List UInt8 := encodeLEBytes 4 (v % 4294967296).toNat

def putWord (m : Mem) (s : Segment) (i : Nat) (v : Int) :=
  (m.writeSpan (slot s i) (word v)).getD m

@[simp] theorem word_length (v : Int) : (word v).length = 4 := encodeLEBytes_length _ _

theorem put_contents {m : Mem} {s : Segment} {i : Nat} (v : Int)
    (fits : i*4+4 ≤ (raw m s).length) :
    raw (putWord m s i v) s = spliceSlice (raw m s) (i*4) (word v) := by
  unfold raw at *
  simp [putWord,Mem.writeSpan,slot,fits]

theorem put_other (m : Mem) (s t : Segment) (i : Nat) (v : Int) (ne : t ≠ s) :
    getSeg (putWord m s i v) t = getSeg m t := by
  unfold putWord
  cases h : m.writeSpan (slot s i) (word v) with
  | none => rfl
  | some m' => exact writeSpan_preserves_other_seg (Ne.symm ne) h

def fill (s : Segment) (xs : List Int) (m : Mem) (i : Nat := 0) : Mem :=
  (xs.foldl (fun (m,k) v => (putWord m s k v,k+1)) (m,i)).1

theorem fill_cons (s : Segment) (x : Int) (xs : List Int) (m : Mem) (i : Nat) :
    fill s (x::xs) m i = fill s xs (putWord m s i x) (i+1) := rfl

theorem fill_other (s t : Segment) (xs : List Int) (m : Mem) (i : Nat)
    (ne : t ≠ s) : getSeg (fill s xs m i) t = getSeg m t := by
  induction xs generalizing m i with
  | nil => rfl
  | cons x xs ih => rw [fill_cons,ih,put_other _ _ _ _ _ ne]

private theorem fill_suffix (s : Segment) (xs : List Int) (m : Mem) (i : Nat)
    (fits : (raw m s).length = (i+xs.length)*4) :
    raw (fill s xs m i) s = (raw m s).take (i*4) ++ xs.flatMap word := by
  induction xs generalizing m i with
  | nil =>
    rw [List.length_nil,Nat.add_zero] at fits
    rw [List.flatMap_nil,List.append_nil,← fits,List.take_length]
    rfl
  | cons x xs ih =>
    rw [List.length_cons] at fits
    have here : i*4+4 ≤ (raw m s).length := by omega
    have cap : (raw (putWord m s i x) s).length = (i+1+xs.length)*4 := by
      rw [put_contents _ here,spliceSlice_length _ _ _ (by rw [word_length]; exact here)]
      omega
    rw [fill_cons,ih _ _ cap,put_contents _ here,spliceSlice]
    have used : ((raw m s).take (i*4) ++ word x).length = (i+1)*4 := by
      rw [List.length_append,List.length_take,word_length]; omega
    rw [List.take_append_of_le_length (Nat.le_of_eq used.symm), List.take_of_length_le (Nat.le_of_eq used),
      List.flatMap_cons,List.append_assoc]

theorem fill_full (s : Segment) (xs : List Int) (m : Mem)
    (fits : (raw m s).length = xs.length * 4) :
    raw (fill s xs m) s = xs.flatMap word := by
  rw [fill_suffix _ _ _ _ (by simpa using fits)]
  rfl

theorem read_word (m : Mem) (s : Segment) (xs : List Int)
    (full : raw m s = xs.flatMap word) (i : Nat) (v : Int) (atI : xs[i]? = some v) :
    m.readSpan (slot s i) = some (word v) := by
  have size : (raw m s).length = xs.length * 4 := by
    rw [full]
    simp [List.length_flatMap,List.map_const',List.sum_replicate_nat]
  have lt : i < xs.length := (List.getElem?_eq_some_iff.mp atI).choose
  change (if i*4+4 ≤ (raw m s).length then some (((raw m s).drop (i*4)).take 4) else none) = _
  rw [ite_eq_left (by omega),full]
  clear size full lt
  induction xs generalizing i with
  | nil => simp at atI
  | cons x xs ih =>
    cases i with
    | zero =>
      simp at atI
      subst x
      rw [Nat.zero_mul,List.drop_zero,List.flatMap_cons,
        List.take_append_of_le_length (by simp),List.take_of_length_le (by simp)]
    | succ i =>
      rw [List.getElem?_cons_succ] at atI
      rw [List.flatMap_cons,List.drop_append,List.drop_eq_nil_of_le (by rw [word_length]; omega),
        List.nil_append,word_length,show (i+1)*4-4 = i*4 by omega]
      exact ih i atI

def WordColumn (lay : SoaLayout) (name : String) (s : Segment) : Prop :=
  ∃ c, lay.findCol name = some c ∧ ∀ i, c.elemSpan i = slot s i

theorem observation_column {lay : SoaLayout} {s : Segment} {col : ColRef}
    (h : lay.findCol col.colPrefix = some (observeColumn s col)) :
    WordColumn lay col.colPrefix s := by
  refine ⟨_,h,fun i => ?_⟩
  simp [SoaColumn.elemSpan,observeColumn,slot]

variable {lay : SoaLayout} {s : Segment} {name : String}

theorem write_scalar (types : List TypeDecl) (c : WordColumn lay name s) (ty : DeclTy)
    (scalar : ty = .i32 ∨ ty = .u32) (m : Mem) (i : Nat) (v : Int) :
    writeSoaVal 16 types lay m name ty i (.intV v) = putWord m s i v := by
  obtain ⟨col,h,address⟩ := c
  rcases scalar with rfl | rfl <;> rw [writeSoaVal.eq_def] <;>
    simp only [h,address] <;> rfl

theorem read_scalar (types : List TypeDecl) (c : WordColumn lay name s) (m : Mem) (i : Nat) :
    (readSoaVal 16 types lay m name .i32 i).asInt =
      fromTwosComp .i32 (readColU32 lay m name i) := by
  obtain ⟨col,h,address⟩ := c
  rw [readSoaVal.eq_def]
  simp only [readColU32,h]
  cases m.readSpan (col.elemSpan i) <;> rfl

theorem read_signed (c : WordColumn lay name s) (m : Mem) (xs : List Int)
    (valid : ∀ v ∈ xs, Coeff v) (full : raw m s = xs.flatMap word) :
    Represents (fun i => fromTwosComp .i32 (readColU32 lay m name i)) xs := by
  intro i hi
  obtain ⟨col,h,address⟩ := c
  have ok := valid xs[i] (List.getElem_mem hi)
  unfold Coeff at ok
  have codec := sat32_encode_decode_roundtrip xs[i] (by omega) (by omega)
  simp only [List.getElem?_eq_getElem hi,readColU32,h]
  simp only [address,read_word m _ _ full i _ (List.getElem?_eq_getElem hi)]
  exact congrArg some (DeclVal.intV.inj codec).symm

theorem read_packed (c : WordColumn lay name s) (m : Mem) (xs : List UInt32)
    (full : raw m s = (xs.map (fun v => (v.toNat : Int))).flatMap word) :
    ((List.range xs.length).map fun i => UInt32.ofNat (readColU32 lay m name i)) = xs := by
  obtain ⟨col,h,address⟩ := c
  apply List.ext_getElem (by simp)
  intro i _ hi
  have atI : (xs.map (fun v => (v.toNat : Int)))[i]? = some (↑xs[i].toNat : Int) := by
    rw [List.getElem?_map,List.getElem?_eq_getElem hi]; rfl
  rw [List.getElem_map,List.getElem_range,readColU32,h]
  simp only [address,read_word m _ _ full i _ atI,word,decodeLEBytes_encodeLEBytes]
  apply UInt32.toNat_inj.mp
  have bound := xs[i].toNat_lt
  rw [UInt32.toNat_ofNat']
  omega

theorem read_current (c : WordColumn lay name s) (m m' : Mem)
    (same : getSeg m' s = getSeg m s) (i : Nat) :
    readColU32 lay m' name i = readColU32 lay m name i := by
  obtain ⟨col,h,address⟩ := c
  simp only [readColU32,h,address,Mem.readSpan,slot,same]

theorem read_values (types : List TypeDecl) (c : WordColumn lay name s) (m : Mem)
    (n : Nat) (xs : List Int) (size : xs.length = n)
    (valid : ∀ v ∈ xs, Coeff v) (full : raw m s = xs.flatMap word) :
    ((List.range n).map fun i => (readSoaVal 16 types lay m name .i32 i).asInt) = xs := by
  apply List.ext_getElem (by simp [size])
  intro i _ hi
  have eq := read_signed c m xs valid full i hi
  rw [List.getElem?_eq_getElem hi] at eq
  rw [List.getElem_map,List.getElem_range,read_scalar _ c]
  exact (Option.some.inj eq).symm

theorem mask_coeff (v : Int) (ok : Coeff v) : maskDeclInt .i32 v = v := by
  unfold Coeff at ok
  have eq : v.emod (2^32) = v % 4294967296 := rfl
  simp only [maskDeclInt,eq]
  split <;> omega

end WrelaVerify.Optics
