/- Read the law and all account names from the same elaborated world.
   The certifier never takes a claimed total or a selected body on trust. -/
import WrelaVerify.SourceConduction

namespace WrelaVerify.Ledger
open WrelaCore WrelaLang FieldEffects ReadEffects Projection

/-- Contiguous byte span covering the first `n` 4-byte `i32` cells of column `c`. -/
def colSpan (n : Nat) (c : SoaColumn) : ByteSpan := ⟨c.seg, c.off, n * 4⟩

private theorem entries_mem {names : List String} {n : Nat} {k : Key} :
    k ∈ entries names (List.range n) ↔ k.1 ∈ names ∧ k.2 < n := by
  rcases k with ⟨x, i⟩
  constructor
  · intro h
    simp only [entries, row, List.mem_flatMap, List.mem_map, List.mem_range] at h
    obtain ⟨j, hj, y, hy, heq⟩ := h
    obtain ⟨rfl, rfl⟩ := Prod.mk.inj heq
    exact ⟨hy, hj⟩
  · rintro ⟨hx, hi⟩
    exact List.mem_flatMap.mpr ⟨i, List.mem_range.mpr hi, List.mem_map.mpr ⟨x, hx, rfl⟩⟩

private theorem row_nodup {names : List String} (hn : names.Nodup) (x : Nat) :
    (row names x).Nodup := by
  induction names with
  | nil => simp [row]
  | cons a ns ih =>
    obtain ⟨hfresh, htail⟩ := List.nodup_cons.mp hn
    simp only [row, List.map_cons, List.nodup_cons]
    refine ⟨?_, ih htail⟩
    intro hmem
    obtain ⟨b, hb, heq⟩ := List.mem_map.mp hmem
    exact hfresh ((Prod.mk.inj heq).1 ▸ hb)

private theorem entries_nodup {names : List String} (hn : names.Nodup)
    {xs : List Nat} (hx : xs.Nodup) : (entries names xs).Nodup := by
  induction xs with
  | nil => simp [entries]
  | cons x xs ih =>
    obtain ⟨fresh, tail⟩ := List.nodup_cons.mp hx
    simp only [entries, List.flatMap_cons]
    refine List.nodup_append.mpr ⟨row_nodup hn x, ih tail, ?_⟩
    intro a ha b hb heq
    subst heq
    simp only [row, List.mem_map] at ha
    obtain ⟨_, _, rfl⟩ := ha
    simp only [List.mem_flatMap, row, List.mem_map] at hb
    obtain ⟨y, hy, _, _, hpair⟩ := hb
    exact fresh ((Prod.mk.inj hpair).2 ▸ hy)

private theorem elemSpan_disjoint_of_colSpan {n : Nat} {c1 c2 : SoaColumn}
    (pos : 0 < n) (hs1 : c1.elemBytes = 4) (hs2 : c2.elemBytes = 4)
    {i j : Nat} (hi : i < n) (hj : j < n)
    (hdisj : (colSpan n c1).disjoint (colSpan n c2) = true) :
    (c1.elemSpan i).disjoint (c2.elemSpan j) = true := by
  have hne : (n * 4 == 0) = false := beq_false_of_ne (by omega)
  have h4 : (4 == 0) = false := rfl
  simp only [ByteSpan.disjoint, colSpan, SoaColumn.elemSpan, hs1, hs2,
    hne, h4, Bool.or_self, Bool.false_eq_true, ↓reduceIte] at hdisj ⊢
  cases hseg : (c1.seg == c2.seg) with
  | false => simp
  | true =>
    simp only [hseg, ↓reduceIte] at hdisj ⊢
    rcases Bool.or_eq_true_iff.mp hdisj with h1 | h2
    · have h1' := of_decide_eq_true h1
      exact Bool.or_eq_true_iff.mpr (Or.inl (decide_eq_true (by omega)))
    · have h2' := of_decide_eq_true h2
      exact Bool.or_eq_true_iff.mpr (Or.inr (decide_eq_true (by omega)))

private theorem colSpan_subspan (c : SoaColumn) (n : Nat) (stride : c.elemBytes = 4)
    (i : Nat) (lt : i < n) (m : Mem) (fits : (colSpan n c).inBounds m = true) :
    m.readSpan (c.elemSpan i) =
      (m.readSpan (colSpan n c)).map (fun xs => (xs.drop (i * 4)).take 4) := by
  simp only [ByteSpan.inBounds, colSpan] at fits
  have bound := of_decide_eq_true fits
  have hi : c.off + i * 4 + 4 ≤ (byteList (getSeg m c.seg)).length := by omega
  simp only [colSpan, SoaColumn.elemSpan, stride, Mem.readSpan, bound, hi, ite_true,
    Option.map_some, List.drop_take, List.take_take, List.drop_drop,
    Nat.min_eq_left (show 4 ≤ n * 4 - i * 4 by omega)]

private theorem colSpan_elem_inBounds (c : SoaColumn) (n : Nat) (stride : c.elemBytes = 4)
    (i : Nat) (lt : i < n) (m : Mem) (fits : (colSpan n c).inBounds m = true) :
    (c.elemSpan i).inBounds m = true := by
  simp only [ByteSpan.inBounds, colSpan] at fits
  have hbound := of_decide_eq_true fits
  simp only [ByteSpan.inBounds, SoaColumn.elemSpan, stride]
  exact decide_eq_true (by omega)

/-- Resolve all account columns once in `O(|names|)` layout lookups instead of
    `O((n * |names|)^2)` per-cell scans. -/
def lookupCols (lay : SoaLayout) (n : Nat) : List String → Option (List (String × SoaColumn))
  | [] => some []
  | name :: rest =>
    match lay.findCol ("field." ++ name) with
    | some c =>
      if decide (c.elemTy = .i32 ∧ c.elemBytes = 4 ∧ n ≤ c.card) then
        (lookupCols lay n rest).map ((name, c) :: ·)
      else none
    | none => none

private theorem lookupCols_props {lay : SoaLayout} {n : Nat} {names : List String}
    {cols : List (String × SoaColumn)} (h : lookupCols lay n names = some cols) :
    cols.map Prod.fst = names ∧
    (∀ x ∈ names, ∃ c, (x, c) ∈ cols) ∧
    (∀ p ∈ cols, lay.findCol ("field." ++ p.1) = some p.2 ∧
      p.2.elemTy = .i32 ∧ p.2.elemBytes = 4 ∧ n ≤ p.2.card) := by
  induction names generalizing cols with
  | nil =>
    simp only [lookupCols, Option.some.injEq] at h
    subst h
    simp
  | cons name rest ih =>
    simp only [lookupCols] at h
    cases hc : lay.findCol ("field." ++ name) with
    | none => simp [hc] at h
    | some c =>
      simp only [hc] at h
      split at h
      · rename_i hcond
        have ⟨hty, hst, hcard⟩ := of_decide_eq_true hcond
        cases hrest : lookupCols lay n rest with
        | none => simp [hrest] at h
        | some restCols =>
          simp only [hrest, Option.map_some, Option.some.injEq] at h
          subst h
          obtain ⟨hmap, hmem, hall⟩ := ih hrest
          refine ⟨by simp [hmap], ?_, ?_⟩
          · intro x hx
            rcases List.mem_cons.mp hx with rfl | hx'
            · exact ⟨c, List.mem_cons_self⟩
            · obtain ⟨cx, hcx⟩ := hmem x hx'
              exact ⟨cx, List.mem_cons_of_mem _ hcx⟩
          · intro p hp
            rcases List.mem_cons.mp hp with rfl | hp'
            · exact ⟨hc, hty, hst, hcard⟩
            · exact hall p hp'
      · contradiction

/-- Column-level schema & pairwise disjointness check: `O(|names|^2)` instead of
    `O((n * |names|)^2)`. -/
def resolveColumns (lay : SoaLayout) (names : List String) (n : Nat) :
    Option (List (String × SoaColumn)) :=
  if decide (0 < n ∧ names.Nodup) then
    match lookupCols lay n names with
    | some cols =>
      if cols.all (fun a => cols.all fun b =>
          decide (a.1 = b.1) || (colSpan n a.2).disjoint (colSpan n b.2)) then
        some cols
      else none
    | none => none
  else none

private theorem resolveColumns_valid {lay : SoaLayout} {names : List String} {n : Nat}
    {cols : List (String × SoaColumn)} (h : resolveColumns lay names n = some cols) :
    0 < n ∧ names.Nodup ∧
    cols.map Prod.fst = names ∧
    (∀ x ∈ names, ∃ c, (x, c) ∈ cols) ∧
    (∀ p ∈ cols, lay.findCol ("field." ++ p.1) = some p.2 ∧
      p.2.elemTy = .i32 ∧ p.2.elemBytes = 4 ∧ n ≤ p.2.card) ∧
    (∀ a ∈ cols, ∀ b ∈ cols, a.1 ≠ b.1 → (colSpan n a.2).disjoint (colSpan n b.2) = true) ∧
    Valid lay (entries names (List.range n)) := by
  unfold resolveColumns at h
  split at h
  · rename_i hnd
    obtain ⟨hpos, hnodup⟩ := of_decide_eq_true hnd
    cases hlu : lookupCols lay n names with
    | none => simp [hlu] at h
    | some cs =>
      simp only [hlu] at h
      split at h
      · rename_i hdisj
        injection h with hEq
        subst hEq
        obtain ⟨hmap, hmem, hall⟩ := lookupCols_props hlu
        have hpair : ∀ a ∈ cs, ∀ b ∈ cs, a.1 ≠ b.1 →
            (colSpan n a.2).disjoint (colSpan n b.2) = true := by
          intro a ha b hb hne
          have h1 := List.all_eq_true.mp hdisj a ha
          have h2 := List.all_eq_true.mp h1 b hb
          rcases Bool.or_eq_true_iff.mp h2 with heq | hd
          · exact False.elim (hne (of_decide_eq_true heq))
          · exact hd
        refine ⟨hpos, hnodup, hmap, hmem, hall, hpair, ?_⟩
        refine ⟨entries_nodup hnodup List.nodup_range, ?_, ?_⟩
        · intro k hk
          obtain ⟨hx, hi⟩ := entries_mem.mp hk
          obtain ⟨c, hc⟩ := hmem k.1 hx
          obtain ⟨hfind, hty, hst, hcard⟩ := hall (k.1, c) hc
          exact ⟨c, hfind, hty, hst, Nat.lt_of_lt_of_le hi hcard⟩
        · intro k hk j hj hne
          obtain ⟨hkx, hki⟩ := entries_mem.mp hk
          obtain ⟨hjx, hji⟩ := entries_mem.mp hj
          obtain ⟨ck, hck⟩ := hmem k.1 hkx
          obtain ⟨cj, hcj⟩ := hmem j.1 hjx
          obtain ⟨hfk, _, hsk, _⟩ := hall (k.1, ck) hck
          obtain ⟨hfj, _, hsj, _⟩ := hall (j.1, cj) hcj
          simp only [location, hfk, hfj]
          by_cases hsame : k.1 = j.1
          · have hcEq : ck = cj := by
              rw [hsame] at hfk
              exact Option.some.inj (hfk.symm.trans hfj)
            subst hcEq
            have hij : k.2 ≠ j.2 := by
              intro h2
              exact hne (Prod.ext hsame h2)
            exact leaf_elemSpan_disjoint4 ck hsk k.2 j.2 hij
          · exact elemSpan_disjoint_of_colSpan hpos hsk hsj hki hji
              (hpair (k.1, ck) hck (j.1, cj) hcj hsame)
      · contradiction
  · contradiction

private theorem colSpan_expand {lay : SoaLayout} {names : List String} {n : Nat}
    {cols : List (String × SoaColumn)} (hres : resolveColumns lay names n = some cols)
    {a b : Mem} (fit : Fits lay (entries names (List.range n)) a)
    (eq : Agrees (cols.map (fun p => colSpan n p.2)) a b) :
    Agrees (view lay (entries names (List.range n))) a b := by
  obtain ⟨hpos, _, _, hmem, hall, _, _⟩ := resolveColumns_valid hres
  refine ⟨eq.size, ?_⟩
  intro sp hsp
  obtain ⟨⟨x, j⟩, hk, rfl⟩ := List.mem_map.mp hsp
  obtain ⟨hx, hj⟩ := entries_mem.mp hk
  obtain ⟨c, hc⟩ := hmem x hx
  obtain ⟨hfind, _, hstride, _⟩ := hall (x, c) hc
  dsimp only at hfind hstride
  have hlastMem : (x, n - 1) ∈ entries names (List.range n) :=
    entries_mem.mpr ⟨hx, by omega⟩
  have hlast := fit (x, n - 1) hlastMem
  simp only [location, hfind, SoaColumn.elemSpan, hstride, ByteSpan.inBounds] at hlast
  have hbound := of_decide_eq_true hlast
  have hfitA : (colSpan n c).inBounds a = true := by
    unfold ByteSpan.inBounds
    simp only [colSpan]
    exact decide_eq_true (by omega)
  have hfitB : (colSpan n c).inBounds b = true := by
    unfold ByteSpan.inBounds
    rw [← eq.size]
    exact hfitA
  have hregMem : colSpan n c ∈ cols.map (fun p => colSpan n p.2) :=
    List.mem_map.mpr ⟨(x, c), hc, rfl⟩
  simp only [location, hfind]
  rw [colSpan_subspan c n hstride j hj a hfitA,
      colSpan_subspan c n hstride j hj b hfitB,
      eq.get _ hregMem]

/-- Row-independent debit/credit pass checker: checks `src ∈ names ∧ dst ∈ names`
    once instead of scanning `20,480`-element `ks` for every `i ∈ 0..n-1`. -/
def checkPassColumns (names : List String) (lane : String) : List TypedDynStmt → Bool
  | [] => true
  | .letS _ _ _ ticket e :: .store _ _ _ src u .i32 a :: .store _ _ _ dst w .i32 b :: rest =>
    decide (ticket ≠ lane ∧ u = lane ∧ w = lane ∧ src ∈ names ∧ dst ∈ names ∧ src ≠ dst) &&
    request lane src e && update false lane src ticket a && update true lane dst ticket b &&
    checkPassColumns names lane rest
  | _ => false

private theorem checkPassColumns_sound (names : List String) (n : Nat) (lane : String)
    (i : Nat) (hi : i < n) (body : List TypedDynStmt)
    (ok : checkPassColumns names lane body = true) :
    checkPass (entries names (List.range n)) lane i body = true := by
  fun_induction checkPassColumns names lane body
  case case1 => rfl
  case case2 sp ck sc ticket e asp ack asc src u a bsp bck bsc dst w b rest ih =>
    simp only [Bool.and_eq_true, decide_eq_true_eq] at ok
    obtain ⟨⟨⟨⟨⟨ht, hu, hw, hsrc, hdst, hne⟩, hreq⟩, hsub⟩, hadd⟩, hrest⟩ := ok
    simp only [checkPass, Bool.and_eq_true, decide_eq_true_eq]
    exact ⟨⟨⟨⟨⟨ht, hu, hw, entries_mem.mpr ⟨hsrc, hi⟩, entries_mem.mpr ⟨hdst, hi⟩, hne⟩,
      hreq⟩, hsub⟩, hadd⟩, ih hrest⟩
  case case3 => contradiction

/-- Row-independent loop kernel check: `O(|body| * |names|)` instead of `O(n^2 * |names|)`. -/
def kernelColumns (p : TypedDeclProg) (lay : SoaLayout) (names : List String) (n : Nat) :
    List TypedDynStmt → Bool
  | [.forEach _ _ _ lane dom body] =>
    !body.isEmpty && decide (extent p lay dom ≤ n) && checkPassColumns names lane body
  | _ => false

private theorem kernelColumns_sound (p : TypedDeclProg) (lay : SoaLayout) (names : List String)
    (n : Nat) (body : List TypedDynStmt)
    (ok : kernelColumns p lay names n body = true) :
    kernel p lay (entries names (List.range n)) body = true := by
  unfold kernelColumns at ok
  split at ok <;> try contradiction
  rename_i sp ck sc lane dom ops
  simp only [Bool.and_eq_true, decide_eq_true_eq] at ok
  obtain ⟨⟨hne, hle⟩, hpass⟩ := ok
  simp only [kernel, Bool.and_eq_true, List.all_eq_true]
  refine ⟨hne, fun i hi => ?_⟩
  exact checkPassColumns_sound names n lane i (Nat.lt_of_lt_of_le (List.mem_range.mp hi) hle) ops hpass

/-- Scheduled pass check over coarse column spans `cols.map (colSpan n)` (`|names|` spans
    instead of `n * |names|` cell spans). -/
def scheduledColumns (p : TypedDeclProg) (lay : SoaLayout) (names : List String) (n : Nat)
    (regions : View) (k : Nat) : Bool :=
  match p.dynamics.drop k with
  | d :: tail => kernelColumns p lay names n d.body && surrounded regions p lay k d tail
  | _ => false

private theorem scheduledColumns_sound (p : TypedDeclProg) (lay : SoaLayout)
    (names : List String) (n : Nat) (cols : List (String × SoaColumn)) (k : Nat)
    (hres : resolveColumns lay names n = some cols)
    (quiet : stepsReadOnly p = true)
    (ok : scheduledColumns p lay names n (cols.map (fun q => colSpan n q.2)) k = true)
    (m : Mem) (s : Safe lay (entries names (List.range n)) m) :
    Conserved lay (entries names (List.range n)) m (evalDeclStep p lay m).1 := by
  unfold scheduledColumns at ok
  split at ok <;> try contradiction
  rename_i d tail schedule
  obtain ⟨inside, around⟩ := Bool.and_eq_true_iff.mp ok
  obtain ⟨first, last⟩ := surround_sound _ _ _ _ _ _ m schedule around
  have valid := (resolveColumns_valid hres).2.2.2.2.2.2
  have before := frame s (colSpan_expand hres s.fits first.symm)
  let ctx := root p lay (atEntry p lay k m)
    ("dyn:" ++ d.name ++ "#" ++ toString (p.dynamics.take k).length)
  have during := kernel_sound ctx d.body rfl quiet
    (kernelColumns_sound p lay names n d.body inside) valid before.safe
  exact before.trans (during.trans (frame during.safe
    (colSpan_expand hres during.safe.fits last.symm)))

/-- Direct column-cell read (avoids repeated `lay.findCol` inside the `0..n-1` loop). -/
def colAmount (m : Mem) (c : SoaColumn) (i : Nat) : Int :=
  match m.readSpan (c.elemSpan i) with
  | some bs => fromTwosComp .i32 (decodeLEBytes bs)
  | none => 0

private def colSumGo (m : Mem) (c : SoaColumn) : Nat → Int → Option Int
  | 0, acc => some acc
  | i + 1, acc =>
    let v := colAmount m c i
    if decide (0 ≤ v) then colSumGo m c i (acc + v) else none

private theorem colSumGo_sound (m : Mem) (c : SoaColumn) (k : Nat) (acc s : Int)
    (h : colSumGo m c k acc = some s) :
    (∀ i < k, 0 ≤ colAmount m c i) ∧
    s = acc + ((List.range k).map (colAmount m c)).sum := by
  induction k generalizing acc with
  | zero =>
    simp only [colSumGo, Option.some.injEq] at h
    subst h
    simp
  | succ k ih =>
    simp only [colSumGo] at h
    split at h
    · rename_i hge
      have hv : 0 ≤ colAmount m c k := of_decide_eq_true hge
      obtain ⟨hlow, hsum⟩ := ih (acc + colAmount m c k) h
      refine ⟨?_, ?_⟩
      · intro i hi
        by_cases heq : i = k
        · subst heq; exact hv
        · exact hlow i (by omega)
      · rw [List.range_succ, List.map_append, List.sum_append]
        simp only [List.map_cons, List.map_nil, List.sum_cons, List.sum_nil, Int.add_zero]
        omega
    · contradiction

def colsSumNonneg (m : Mem) (n : Nat) : List (String × SoaColumn) → Option Int
  | [] => some 0
  | (_, c) :: rest =>
    if (colSpan n c).inBounds m then
      match colSumGo m c n 0, colsSumNonneg m n rest with
      | some s1, some s2 => some (s1 + s2)
      | _, _ => none
    else none

private theorem list_sum_map_add {α : Type} (xs : List α) (f g : α → Int) :
    (xs.map f).sum + (xs.map g).sum = (xs.map fun a => f a + g a).sum := by
  induction xs with
  | nil => simp
  | cons a xs ih =>
    simp only [List.map_cons, List.sum_cons]
    omega

private theorem total_entries_swap (lay : SoaLayout) (m : Mem) (names : List String)
    (xs : List Nat) :
    total lay m (entries names xs) =
      (names.map fun name => (xs.map fun i => amount lay m (name, i)).sum).sum := by
  induction xs with
  | nil =>
    simp only [entries, List.flatMap_nil, total, List.map_nil, List.sum_nil]
    induction names with
    | nil => rfl
    | cons _ ns ih =>
      simp only [List.map_cons, List.sum_cons, Int.zero_add]
      exact ih
  | cons x xs ih =>
    have hstep : entries names (x :: xs) = row names x ++ entries names xs := by
      simp [entries]
    rw [hstep, total_add, ih]
    have hrow : total lay m (row names x) = (names.map fun name => amount lay m (name, x)).sum := by
      simp [total, row, List.map_map, Function.comp_def]
    rw [hrow]
    simpa only [List.map_cons, List.sum_cons] using
      list_sum_map_add names (fun name => amount lay m (name, x))
        (fun name => (xs.map fun i => amount lay m (name, i)).sum)

private theorem colsSumNonneg_sound (lay : SoaLayout) (m : Mem) (n : Nat)
    (cols : List (String × SoaColumn)) (s : Int)
    (hcols : ∀ p ∈ cols, lay.findCol ("field." ++ p.1) = some p.2 ∧ p.2.elemBytes = 4)
    (hok : colsSumNonneg m n cols = some s) :
    (∀ p ∈ cols, ∀ i < n, (location lay (p.1, i)).inBounds m = true ∧ 0 ≤ amount lay m (p.1, i)) ∧
    s = (cols.map fun p => ((List.range n).map fun i => amount lay m (p.1, i)).sum).sum := by
  induction cols generalizing s with
  | nil =>
    simp only [colsSumNonneg, Option.some.injEq] at hok
    subst hok
    simp
  | cons hd rest ih =>
    rcases hd with ⟨name, c⟩
    simp only [colsSumNonneg] at hok
    split at hok
    · rename_i hbd
      cases h1 : colSumGo m c n 0 with
      | none => simp [h1] at hok
      | some s1 =>
        cases h2 : colsSumNonneg m n rest with
        | none => simp [h1, h2] at hok
        | some s2 =>
          simp only [h1, h2, Option.some.injEq] at hok
          subst hok
          have ⟨hfind, hstride⟩ := hcols (name, c) List.mem_cons_self
          dsimp only at hfind hstride
          obtain ⟨hnn1, hsum1⟩ := colSumGo_sound m c n 0 s1 h1
          obtain ⟨hrestProps, hsum2⟩ := ih s2 (fun p hp => hcols p (List.mem_cons_of_mem _ hp)) h2
          have hamEq : ∀ i, amount lay m (name, i) = colAmount m c i := by
            intro i
            simp only [amount, colAmount, location, hfind]
            rfl
          refine ⟨?_, ?_⟩
          · intro p hp i hi
            rcases List.mem_cons.mp hp with rfl | hp'
            · refine ⟨?_, by rw [hamEq i]; exact hnn1 i hi⟩
              simp only [location, hfind]
              exact colSpan_elem_inBounds c n hstride i hi m hbd
            · exact hrestProps p hp' i hi
          · simp only [List.map_cons, List.sum_cons, hsum2]
            have hmapEq : ((List.range n).map fun i => amount lay m (name, i)) =
                (List.range n).map (colAmount m c) :=
              List.map_congr_left fun i _ => hamEq i
            rw [hmapEq, hsum1, Int.zero_add]
    · contradiction

/-- Single-pass O(n * |names|) initial-state check with hoisted column lookup. -/
def initializedColumns (p : TypedDeclProg) (lay : SoaLayout)
    (cols : List (String × SoaColumn)) (n expected : Nat) : Bool :=
  let start := initDeclMem p lay
  decide ((expected : Int) ≤ ceiling) &&
    colsSumNonneg start n cols == some (expected : Int)

private theorem initializedColumns_sound (p : TypedDeclProg) (lay : SoaLayout)
    (names : List String) (cols : List (String × SoaColumn)) (n expected : Nat)
    (hres : resolveColumns lay names n = some cols)
    (ok : initializedColumns p lay cols n expected = true) :
    Safe lay (entries names (List.range n)) (initDeclMem p lay) ∧
    total lay (initDeclMem p lay) (entries names (List.range n)) = (expected : Int) := by
  obtain ⟨_, _, hmap, hmem, hall, _, _⟩ := resolveColumns_valid hres
  simp only [initializedColumns, Bool.and_eq_true, decide_eq_true_eq, beq_iff_eq] at ok
  obtain ⟨hcap, hsumOk⟩ := ok
  let start := initDeclMem p lay
  obtain ⟨hcell, hsumEq⟩ := colsSumNonneg_sound lay start n cols (expected : Int)
    (fun q hq => let r := hall q hq; ⟨r.1, r.2.2.1⟩) hsumOk
  have htot : total lay start (entries names (List.range n)) = (expected : Int) := by
    rw [total_entries_swap, ← hmap, List.map_map]
    exact hsumEq.symm
  refine ⟨⟨?_, ?_, htot ▸ hcap⟩, htot⟩
  · intro k hk
    obtain ⟨hx, hi⟩ := entries_mem.mp hk
    obtain ⟨c, hc⟩ := hmem k.1 hx
    exact (hcell (k.1, c) hc k.2 hi).1
  · intro k hk
    obtain ⟨hx, hi⟩ := entries_mem.mp hk
    obtain ⟨c, hc⟩ := hmem k.1 hx
    exact (hcell (k.1, c) hc k.2 hi).2

/-- Fast column-structured multi-account ledger check: checks schema (`O(|names|^2)`),
    `stepsReadOnly`, and coarse-span schedule (`O(|dynamics| * |names|)`) BEFORE
    the linear `O(n * |names|)` initial-memory scan. -/
def inventoryColumns (p : TypedDeclProg) (lay : SoaLayout) (names : List String)
    (n expected : Nat) : Bool :=
  match resolveColumns lay names n with
  | none => false
  | some cols =>
    let regions := cols.map (fun q => colSpan n q.2)
    stepsReadOnly p &&
    (List.range p.dynamics.length).any (scheduledColumns p lay names n regions) &&
    initializedColumns p lay cols n expected

private theorem inventoryColumns_sound (p : TypedDeclProg) (lay : SoaLayout)
    (names : List String) (n expected : Nat)
    (ok : inventoryColumns p lay names n expected = true) (t : Nat) :
    let ks := entries names (List.range n)
    let m := evalDeclSteps p lay (initDeclMem p lay) t
    Valid lay ks ∧ stepsReadOnly p = true ∧ Safe lay ks m ∧ total lay m ks = (expected : Int) := by
  unfold inventoryColumns at ok
  split at ok <;> try contradiction
  rename_i cols hres
  simp only [Bool.and_eq_true, List.any_eq_true] at ok
  obtain ⟨⟨quiet, k, _, sched⟩, init⟩ := ok
  have valid := (resolveColumns_valid hres).2.2.2.2.2.2
  refine ⟨valid, quiet, ?_⟩
  induction t with
  | zero => exact initializedColumns_sound p lay names cols n expected hres init
  | succ t ih =>
    rw [last_step]
    have next := scheduledColumns_sound p lay names n cols k hres quiet sched _ ih.1
    exact ⟨next.safe, next.value.trans ih.2⟩

def inventory (p : TypedDeclProg) (lay : SoaLayout) (names : List String) (n expected : Nat) : Bool :=
  match names with
  | [] => false
  | [name] => Conduction.check p lay name n expected
  | _ :: _ :: _ => inventoryColumns p lay names n expected

theorem inventory_sound (p : TypedDeclProg) (lay : SoaLayout) (names : List String)
    (n expected : Nat) (pos : 0 < n) (ok : inventory p lay names n expected = true) (t : Nat) :
    let ks := entries names (List.range n)
    let m := evalDeclSteps p lay (initDeclMem p lay) t
    Valid lay ks ∧ stepsReadOnly p = true ∧ Safe lay ks m ∧ total lay m ks = (expected : Int) := by
  unfold inventory at ok
  split at ok
  · contradiction
  · exact Conduction.check_sound _ _ _ _ _ pos ok t
  · exact inventoryColumns_sound p lay _ n expected ok t

def checkQuery (p : TypedDeclProg) (lay : SoaLayout) (k : Nat) : TypedExpr → Bool
  | .binop _ .bool _ _ .eq
      (.soacReduce _ .i32 _ _ .add (.lit _ .i32 _ _ 0)
        (.forExpr _ .i32 _ _ lane dom e)) (.lit _ .i32 _ _ expected) =>
    match domainCardOf p.env dom, fields lane dom k e with
    | some n,some names =>
      (lay.pools.find? (·.poolName == dom)).isNone && n > 0 && inventory p lay names n expected
    | _,_ => false
  | _ => false

theorem query_sound (ctx : EvalCtx) (e : TypedExpr) (k : Nat) (depth : k+1 ≤ 1021)
    (live : ctx.inPrev = false) (ok : checkQuery ctx.prog ctx.lay k e = true) (t : Nat) :
    let m := evalDeclSteps ctx.prog ctx.lay (initDeclMem ctx.prog ctx.lay) t
    (evalTypedExpr 1024 ctx m e).1.asBool = true := by
  unfold checkQuery at ok
  split at ok <;> try contradiction
  rename_i _ _ _ _ _ _ _ _ _ sp ck sc lane dom body nsp nck nsc expected
  split at ok <;> try contradiction
  rename_i n names hn read
  simp only [Bool.and_eq_true,Option.isNone_iff_eq_none] at ok
  obtain ⟨⟨pool,pos⟩,ledger⟩ := ok
  obtain ⟨v,quiet,s,sum⟩ := inventory_sound ctx.prog ctx.lay names n expected
    (of_decide_eq_true pos) ledger t
  let m := evalDeclSteps ctx.prog ctx.lay (initDeclMem ctx.prog ctx.lay) t
  have rows := read_rows k 1021 depth ((ctx.childHold "l").childHold "s") m lane dom body
    names sp ck sc n live quiet hn pool read v s
  have fold := fold_exact names (List.range n) v s 0 (Int.le_refl _) (by simpa using s.cap)
  have cap : (expected : Int) ≤ ceiling := sum ▸ s.cap
  simp only [Int.zero_add,sum] at fold
  dsimp only
  rw [evalTypedExpr]
  dsimp only
  rw [evalTypedExpr]
  dsimp only
  rw [evalTypedExpr]
  dsimp only
  have init (c : EvalCtx) (a : Span) (b : ClockId) (d : BlanketScope) :
      evalTypedExpr 1022 c m (.lit a .i32 b d 0) = (.intV 0,m) := rfl
  rw [init]
  dsimp only
  erw [rows]
  dsimp only
  erw [fold]
  change ((expected : Int) == maskDeclInt .i32 expected) = true
  rw [mask_id (by omega) cap]
  exact beq_self_eq_true _

def certify (p : TypedDeclProg) (lay : SoaLayout) (name : String) : Bool :=
  match p.laws.filter (·.name == name) with
  | [lw] => checkQuery p lay 64 lw.expr
  | _ => false

theorem observed (p : TypedDeclProg) (lay : SoaLayout) (name : String)
    (ok : certify p lay name = true) (t : Nat) :
    (name,true) ∈ evalLaws p lay (evalDeclSteps p lay (initDeclMem p lay) t) := by
  unfold certify at ok
  split at ok <;> try contradiction
  rename_i law found
  have h : law ∈ p.laws.filter (·.name == name) := by simp [found]
  obtain ⟨mem,eq⟩ := List.mem_filter.mp h
  rw [← List.zipIdx_map_fst 0 p.laws] at mem
  obtain ⟨⟨l,i⟩,hin,he⟩ := List.mem_map.mp mem
  change l = law at he
  subst l
  refine List.mem_map.mpr ⟨(law,i),hin,Prod.ext (beq_iff_eq.mp eq) ?_⟩
  let m := evalDeclSteps p lay (initDeclMem p lay) t
  let ctx := Projection.root p lay m ("law:" ++ law.name ++ "#" ++ toString i)
  exact query_sound ctx law.expr 64 (by decide) rfl ok t

end WrelaVerify.Ledger
