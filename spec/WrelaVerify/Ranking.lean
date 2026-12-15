/- Specification of the retained prefix. No assumption about distinct
   scores, or separation between the k-th and (k+1)-st values. -/
import WrelaLang.Ranking

namespace WrelaVerify.Rank
open WrelaIR

abbrev Entry := Nat × Int

def Earlier (a b : Entry) := a.2 > b.2 ∨ (a.2 = b.2 ∧ a.1 ≤ b.1)

theorem better (a b : Entry) :
    topKBetter a b = true ↔ a.2 > b.2 ∨ (a.2 = b.2 ∧ a.1 < b.1) := by
  unfold topKBetter
  split <;> simp_all <;> omega

theorem Earlier.trans {a b c : Entry} (ab : Earlier a b) (bc : Earlier b c) : Earlier a c := by
  unfold Earlier at *
  omega

theorem Earlier.of_win {a b : Entry} (h : topKBetter a b = true) : Earlier a b := by
  rw [better] at h
  unfold Earlier
  omega

theorem Earlier.of_loss {a b : Entry} (h : ¬ topKBetter a b = true) : Earlier b a := by
  rw [better] at h
  unfold Earlier
  omega

abbrev Sorted (xs : List Entry) := xs.Pairwise Earlier

theorem insert_perm (x : Entry) (xs : List Entry) :
    (topKInsert.go x xs).Perm (x :: xs) := by
  induction xs with
  | nil => exact .refl _
  | cons y ys ih =>
    rw [topKInsert.go]
    split
    · exact .refl _
    · exact (ih.cons y).trans (.swap x y ys)

theorem insert_sorted (x : Entry) {xs : List Entry} (h : Sorted xs) :
    Sorted (topKInsert.go x xs) := by
  induction xs with
  | nil => exact List.pairwise_singleton _ _
  | cons y ys ih =>
    obtain ⟨head,tail⟩ := List.pairwise_cons.mp h
    rw [topKInsert.go]
    split
    · rename_i win
      have first := Earlier.of_win win
      refine List.pairwise_cons.mpr ⟨?_,h⟩
      intro z hz
      rcases List.mem_cons.mp hz with rfl | hz
      · exact first
      · exact first.trans (head z hz)
    · rename_i lose
      refine List.pairwise_cons.mpr ⟨?_,ih tail⟩
      intro z hz
      rcases List.mem_cons.mp ((insert_perm x ys).mem_iff.mp hz) with rfl | hz
      · exact Earlier.of_loss lose
      · exact head z hz

theorem step_sorted (k : Nat) {xs : List Entry} (h : Sorted xs) (x : Entry) :
    Sorted (topKInsert k xs x) :=
  (insert_sorted x h).take

theorem step_size (k : Nat) (xs : List Entry) (x : Entry) :
    (topKInsert k xs x).length = min k (xs.length+1) := by
  rw [topKInsert, List.length_take, (insert_perm x xs).length_eq, List.length_cons]


def ahead (pivot x : Entry) : Bool :=
  decide (x.2 > pivot.2 ∨ (x.2 = pivot.2 ∧ x.1 ≤ pivot.1))

theorem ahead_iff (pivot x : Entry) : ahead pivot x = true ↔ Earlier x pivot :=
  decide_eq_true_iff

/-- Count all scores on the good side of an arbitrary signed threshold
    and index tie break. A sorted prefix retains every one up to capacity. -/
theorem take_count (pivot : Entry) {xs : List Entry} (h : Sorted xs) (k : Nat) :
    ((xs.take k).filter (ahead pivot)).length =
      min k (xs.filter (ahead pivot)).length := by
  induction xs generalizing k with
  | nil => simp
  | cons x xs ih =>
    obtain ⟨first,rest⟩ := List.pairwise_cons.mp h
    cases k with
    | zero => simp
    | succ k =>
      by_cases yes : ahead pivot x
      · simp only [List.take_succ_cons, List.filter_cons, yes, ite_true, List.length_cons,
          ih rest k]
        omega
      · have bad : xs.filter (ahead pivot) = [] := by
          refine List.filter_eq_nil_iff.mpr ?_
          intro y hy earlier
          exact yes ((ahead_iff _ _).mpr ((first y hy).trans ((ahead_iff _ _).mp earlier)))
        simp only [List.take_succ_cons,List.filter_cons,ite_eq_right yes,ih rest k,bad]
        simp

theorem step_count (pivot : Entry) {xs : List Entry} (h : Sorted xs) (x : Entry) (k : Nat) :
    ((topKInsert k xs x).filter (ahead pivot)).length =
      min k ((x :: xs).filter (ahead pivot)).length := by
  rw [topKInsert, take_count pivot (insert_sorted x h),
    ((insert_perm x xs).filter (ahead pivot)).length_eq]

theorem fold_facts (k : Nat) (xs acc : List Entry) (sorted : Sorted acc)
    (size : acc.length ≤ k) :
    let ys := xs.foldl (topKInsert k) acc
    Sorted ys ∧ ys.length = min k (xs.length + acc.length) ∧
      ∀ pivot, (ys.filter (ahead pivot)).length =
        min k ((xs.filter (ahead pivot)).length + (acc.filter (ahead pivot)).length) := by
  induction xs generalizing acc with
  | nil =>
    simp only [List.foldl_nil,List.length_nil,List.filter_nil,Nat.zero_add]
    exact ⟨sorted,(Nat.min_eq_right size).symm,fun _ =>
      (Nat.min_eq_right (Nat.le_trans (List.length_filter_le _ _) size)).symm⟩
  | cons x xs ih =>
    rw [List.foldl_cons]
    obtain ⟨ord,n,counts⟩ := ih (topKInsert k acc x) (step_sorted k sorted x)
      (by rw [step_size]; omega)
    refine ⟨ord,?_,?_⟩
    · rw [n,step_size,List.length_cons]
      omega
    · intro pivot
      rw [counts,step_count pivot sorted,List.filter_cons,List.filter_cons]
      split <;> (try simp only [List.length_cons]) <;> omega
/-- No new address is invented, nor can a retained address be duplicated.
    Use a subpermutation to track multiplicities even when all scores tie. -/
theorem fold_sublist (k : Nat) (xs acc : List Entry) :
    ∃ rest, ((xs.foldl (topKInsert k) acc) ++ rest).Perm (xs ++ acc) := by
  induction xs generalizing acc with
  | nil => exact ⟨[],by simp⟩
  | cons x xs ih =>
    obtain ⟨ys,h⟩ := ih (topKInsert k acc x)
    let full := topKInsert.go x acc
    refine ⟨ys ++ full.drop k,?_⟩
    rw [List.foldl_cons,← List.append_assoc]
    apply (h.append_right _).trans
    rw [List.append_assoc]
    change (xs ++ (full.take k ++ full.drop k)).Perm _
    rw [List.take_append_drop]
    apply (List.Perm.append_left xs (insert_perm x acc)).trans
    exact List.perm_middle

theorem winners (k : Nat) (scores : List Int) :
    (selectTopK k scores).length = min k scores.length ∧
    (selectTopK k scores).Nodup ∧
    ∀ i ∈ selectTopK k scores, i < scores.length := by
  let entries := (List.range scores.length).zip scores
  have index : entries.map Prod.fst = List.range scores.length := by
    simp [entries,List.map_fst_zip]
  obtain ⟨_,size,_⟩ := fold_facts k entries [] (by simp [Sorted]) (by simp)
  obtain ⟨rest,h⟩ := fold_sublist k entries []
  have addr := h.map Prod.fst
  rw [List.append_nil,List.map_append,index] at addr
  refine ⟨?_,?_,?_⟩
  · unfold selectTopK
    rw [List.length_map]
    simpa [entries] using size
  · exact (List.pairwise_append.mp (addr.nodup_iff.mpr List.nodup_range)).1
  · intro i hi
    exact List.mem_range.mp (addr.mem_iff.mp (List.mem_append_left _ hi))

theorem ranked8_width {k : Nat} {scores : List Int} (eight : scores.length = 8) (width : k ≤ 8) :
    (ranked8 k scores).length = 8 := by
  simp only [ranked8,List.length_append,List.length_map,List.length_replicate,(winners k scores).1]
  omega

end WrelaVerify.Rank
