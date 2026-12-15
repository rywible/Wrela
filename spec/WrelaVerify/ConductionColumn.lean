/- Column schema and frame facts. Check the contiguous span once for
   surrounding passes. Recover the individual reads by slicing it. -/
import WrelaVerify.ConductionLoop

namespace WrelaVerify.Conduction
open WrelaCore WrelaLang Ledger Projection

structure Schema (lay : SoaLayout) (name : String) (n : Nat) (c : SoaColumn) : Prop where
  found : lay.findCol ("field." ++ name) = some c
  elem : c.elemTy = .i32
  stride : c.elemBytes = 4
  card : c.card = n

variable {lay : SoaLayout} {name : String} {n i : Nat} {c : SoaColumn}

private theorem unique (name : String) (xs : List Nat) (h : xs.Nodup) :
    (entries [name] xs).Nodup := by
  induction xs with
  | nil => simp [entries]
  | cons x xs ih =>
    obtain ⟨fresh,tail⟩ := List.nodup_cons.mp h
    apply List.nodup_cons.mpr
    refine ⟨?_,ih tail⟩
    change (name,x) ∉ xs.flatMap (row [name])
    simp [row]
    exact fresh

theorem column_iff {k : Key} :
    k ∈ column name n ↔ k.1 = name ∧ k.2 < n := by
  rcases k with ⟨x,i⟩
  simp [column,entries,row,eq_comm]
  exact and_comm

theorem Schema.valid (h : Schema lay name n c) : Valid lay (column name n) := by
  refine ⟨unique name _ List.nodup_range,?_,?_⟩
  · rintro ⟨x,i⟩ mem
    obtain ⟨e,lt⟩ := column_iff.mp mem
    exact ⟨c,by rw [e,h.found],h.elem,h.stride,h.card.symm ▸ lt⟩
  · rintro ⟨x,i⟩ hi ⟨y,j⟩ hj ne
    obtain ⟨rfl,_⟩ := (show x = name ∧ i < n from column_iff.mp hi)
    obtain ⟨rfl,_⟩ := (show y = x ∧ j < n from column_iff.mp hj)
    simp only [location,h.found]
    exact leaf_elemSpan_disjoint4 c h.stride _ _ (by intro eq; exact ne (by rw [eq]))

def region (c : SoaColumn) : ByteSpan := ⟨c.seg,c.off,c.card*4⟩

private theorem subspan (c : SoaColumn) (stride : c.elemBytes = 4)
    (i : Nat) (lt : i < c.card) (m : Mem) (fits : (region c).inBounds m = true) :
    m.readSpan (c.elemSpan i) =
      (m.readSpan (region c)).map (fun xs => (xs.drop (i*4)).take 4) := by
  simp only [ByteSpan.inBounds,region] at fits
  have bound := of_decide_eq_true fits
  have hi : c.off + i*4 + 4 ≤ (byteList (getSeg m c.seg)).length := by omega
  simp only [region,SoaColumn.elemSpan,stride,Mem.readSpan,bound,hi,ite_true,
    Option.map_some,List.drop_take,List.take_take,List.drop_drop,Nat.min_eq_left (show 4 ≤ c.card*4-i*4 by omega)]

theorem Schema.expand (h : Schema lay name n c) {a b : Mem} (pos : 0 < n)
    (fit : Ledger.Fits lay (column name n) a) (eq : Agrees [region c] a b) :
    Agrees (view lay (column name n)) a b := by
  have last := fit (name,n-1) (column_mem.mpr (by omega))
  simp only [location,h.found,SoaColumn.elemSpan,h.stride,ByteSpan.inBounds] at last
  have bound := of_decide_eq_true last
  have first : (region c).inBounds a = true := by
    unfold ByteSpan.inBounds
    simp only [region,h.card]
    exact decide_eq_true (by omega)
  have second : (region c).inBounds b = true := by
    unfold ByteSpan.inBounds
    rw [← eq.size]
    exact first
  refine ⟨eq.size,?_⟩
  intro sp mem
  obtain ⟨⟨x,j⟩,hk,rfl⟩ := List.mem_map.mp mem
  obtain ⟨rfl,lt⟩ := (show x = name ∧ j < n from column_iff.mp hk)
  have idx : j < c.card := h.card.symm ▸ lt
  simp only [location,h.found]
  rw [subspan c h.stride j idx a first,subspan c h.stride j idx b second,
    eq.get _ List.mem_cons_self]

end WrelaVerify.Conduction
