import WrelaVerify.TableProbe
import WrelaLang.DeclEval

namespace WrelaVerify.TableMemory
open WrelaCore WrelaLang WrelaLang.HTable8

variable {ws : Words} {key value : UInt32} {i j : Nat}

theorem codec (size : ws.length = width) :
    let bytes := encodeLeafVal .htable8 (.htable8V ws)
    bytes.length = 68 ∧ decodeLeafVal .htable8 bytes = .htable8V ws := by
  have fit : ∀ v ∈ ws.map UInt32.toNat, v < 256^4 := by
    intro v hv
    obtain ⟨u,_,rfl⟩ := List.mem_map.mp hv
    exact UInt32.toNat_lt_size u
  have dec := decodeLaneWords_encodeLaneWords 4 _ fit
  rw [List.length_map,size] at dec
  have pad : (ws ++ empty).take width = ws := List.take_left' size
  have recover : (ws.map UInt32.toNat).map UInt32.ofNat = ws := by
    simp [List.map_map,Function.comp_def]
  simp only [encodeLeafVal,pad,encodeLaneWords_length, List.length_map,size,decodeLeafVal,dec,recover]
  decide

theorem flag_at (hi : i < capacity) (hj : j < capacity) :
    (flag i).toBitVec.getLsbD j = decide (i = j) := by
  have cert : ∀ a b : Fin 8,
      (flag a.val).toBitVec.getLsbD b.val = decide (a.val = b.val) := by decide +kernel
  exact cert ⟨i,hi⟩ ⟨j,hj⟩

theorem slot_info (found : slot ws key = some i) :
    i < capacity ∧ (!occupied ws i || keyAt ws i == key) = true := by
  simp only [slot,HTable.locate,show (capacity == 0) = false by decide,
    Bool.false_eq_true,↓reduceIte] at found
  exact TableProbe.reachable (by decide) found

theorem preserved_size (key value : UInt32) : (put ws key value).length = ws.length := by
  unfold put
  generalize slot ws key = s
  cases s <;> simp [Option.elim,commit]

theorem flags (size : ws.length = width) (hi : i < capacity) (hj : j < capacity) :
    occupied (commit ws i key value) j = (occupied ws j || decide (i = j)) := by
  have positive : 0 < ws.length := by rw [size]; decide
  have h0 : 1 + i ≠ 0 := by omega
  have h1 : 1 + capacity + i ≠ 0 := by omega
  simp only [occupied,word,commit,List.getElem?_set_ne h0,List.getElem?_set_ne h1,
    List.getElem?_set_self positive,Option.getD_some,UInt32.toBitVec_or,BitVec.getLsbD_or,
    flag_at hi hj]

theorem selected (size : ws.length = width) (hi : i < capacity) :
    keyAt (commit ws i key value) i = key ∧ valueAt (commit ws i key value) i = value := by
  have h : 1 + capacity + i ≠ 1 + i := by unfold capacity; omega
  have a : 1 + i < ws.length := by unfold width at size; omega
  have b : 1 + capacity + i < ws.length := by unfold width at size; omega
  simp only [keyAt,valueAt,word,commit,List.getElem?_set_ne h,
    List.getElem?_set_self (show 1+i < (ws.set 0 (ws[0]?.getD 0 ||| flag i)).length by simpa using a),
    List.getElem?_set_self (show 1+capacity+i <
      ((ws.set 0 (ws[0]?.getD 0 ||| flag i)).set (1+i) key).length by simpa using b),
    Option.getD_some,and_self]

theorem other (size : ws.length = width) (hi : i < capacity) (hj : j < capacity)
    (diff : i ≠ j) :
    occupied (commit ws i key value) j = occupied ws j ∧
    keyAt (commit ws i key value) j = keyAt ws j ∧
    valueAt (commit ws i key value) j = valueAt ws j := by
  rw [flags size hi hj]
  have a : 1 + capacity + i ≠ 1 + j := by omega
  have b : 1 + i ≠ 1 + capacity + j := by omega
  have c : 1 + i ≠ 1 + j := by omega
  have d : 1 + capacity + i ≠ 1 + capacity + j := by omega
  have e : 0 ≠ 1 + j := by omega
  have f : 0 ≠ 1 + capacity + j := by omega
  simp only [diff,decide_false,Bool.or_false,keyAt,valueAt,word,commit,
    List.getElem?_set_ne a,List.getElem?_set_ne b,List.getElem?_set_ne c,
    List.getElem?_set_ne d,List.getElem?_set_ne e,List.getElem?_set_ne f,and_self]

theorem same_slot (size : ws.length = width) (found : slot ws key = some i) :
    slot (commit ws i key value) key = some i := by
  obtain ⟨hi,stop⟩ := slot_info found
  suffices slot (commit ws i key value) key = slot ws key from this.trans found
  simp only [slot,HTable.locate,show (capacity == 0) = false by decide,
    Bool.false_eq_true,↓reduceIte]
  apply TableProbe.congruent (by decide)
  intro j hj
  by_cases eq : i = j
  · subst j
    rw [(selected size hi).1,stop]
    simp
  · obtain ⟨o,k,_⟩ := other (key := key) (value := value) size hi hj eq
    rw [o,k]

private theorem found_iff {s : Option Nat} :
    s.elim (-1 : Int) (fun i => if occupied ws i then 1 else 0) ≠ -1 ↔
      ∃ i, s = some i := by
  cases s with
  | none => simp [Option.elim]
  | some i => cases h : occupied ws i <;> simp [Option.elim,h]

theorem lookup_put (size : ws.length = width) (free : status ws key ≠ -1) :
    status (put ws key value) key = 1 ∧ lookup (put ws key value) key = value := by
  unfold status at free
  obtain ⟨i,hs⟩ := found_iff.mp free
  have hi := (slot_info hs).1
  have changeAt : put ws key value = commit ws i key value := by
    unfold put
    rw [hs]
    rfl
  rw [changeAt]
  unfold status lookup
  rw [same_slot size hs]
  simp only [Option.elim,flags size hi hi, decide_true, Bool.or_true,↓reduceIte,(selected size hi).2,
    and_self]

theorem full (miss : status ws key = -1) :
    put ws key value = ws ∧ lookup ws key = 0 := by
  unfold status at miss
  have hs : slot ws key = none :=
    Option.eq_none_iff_forall_not_mem.mpr (fun i h => found_iff.mpr ⟨i,h⟩ miss)
  unfold put lookup
  rw [hs]
  exact ⟨rfl,rfl⟩

end WrelaVerify.TableMemory
