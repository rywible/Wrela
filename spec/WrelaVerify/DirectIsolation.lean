/- Distinct active invocations of a checked direct pass commute. -/
import WrelaVerify.DirectRefinement

namespace WrelaVerify.Shader
open WrelaBackends WrelaBackends.Direct

theorem lanes_disjoint {d : Dispatch} (ok : d.valid = true) {a b : Write}
    (ha : a ∈ d.writes) (hb : b ∈ d.writes)
    {x y i j : Word} (hx : x ∈ a.bases) (hy : y ∈ b.bases)
    (hi : i < a.card) (hj : j < b.card) (ne : i ≠ j) :
    x + i ≠ y + j := by
  simp only [Dispatch.valid, Write.separated, Bool.and_eq_true, Bool.or_eq_true,
    List.all_eq_true, beq_iff_eq, decide_eq_true_eq] at ok
  have bx := ((ok.2 _ ha).1.2 _ hx).2
  have by' := ((ok.2 _ hb).1.2 _ hy).2
  have sep := (ok.2 _ ha).2 _ hb _ hx _ hy
  rw [BitVec.lt_def] at hi hj
  intro eq
  have hit := congrArg BitVec.toNat eq
  rw [BitVec.toNat_add, BitVec.toNat_add, Nat.mod_eq_of_lt (show x.toNat + i.toNat < 2^32 by omega),
    Nat.mod_eq_of_lt (show y.toNat + j.toNat < 2^32 by omega)] at hit
  exact ne (BitVec.toNat_inj.mp (by rcases sep with (rfl | h) | h <;> omega))

def replace (m : Heap) (x v : Word) : Heap :=
  fun y => if y == x then some v else m y

private theorem elsewhere (m : Heap) (v : Word) {x y : Word} (ne : y ≠ x) :
    replace m x v y = m y := by simp [replace, ne]

theorem replace_commute (m : Heap) (a b : Word) {x y : Word} (ne : x ≠ y) :
    replace (replace m x a) y b = replace (replace m y b) x a := by
  funext i
  by_cases eq : i = x
  · subst i
    simp [replace, ne]
  · simp [replace, eq]

def nextValue (i : Word) (w : Write) (m : Heap) : Option Word := do
  let _ ← m (w.dst + i)
  result i m w

theorem next_elsewhere (i : Word) (w : Write) (m : Heap) (x v : Word)
    (away : ∀ b ∈ w.bases, b+i ≠ x) :
    nextValue i w (replace m x v) = nextValue i w m := by
  have hd : w.dst + i ≠ x := away _ (List.mem_cons_self ..)
  have rh : read i (replace m x v) w.rhs = read i m w.rhs := by
    cases e : w.rhs with
    | bits _ => rfl
    | column b => exact elsewhere _ _ (away b (by simp [Write.bases,e]))
  unfold nextValue result
  rw [elsewhere _ _ hd, rh]

theorem value_update {i : Word} {w : Write} (hi : i < w.card) (m : Heap) :
    applyWrite i m w = (nextValue i w m).map (replace m (w.dst + i)) := by
  rw [applyWrite, ite_eq_left hi]
  unfold nextValue store
  cases m (w.dst+i) <;> cases result i m w <;> rfl

abbrev State := Option Heap

def effect (i : Word) (s : State) (w : Write) : State :=
  s.bind (fun m => applyWrite i m w)

theorem writes_commute {d : Dispatch} (ok : d.valid = true) {a b : Write}
    (ha : a ∈ d.writes) (hb : b ∈ d.writes)
    {i j : Word} (ne : i ≠ j) (s : State) :
    effect j (effect i s a) b = effect i (effect j s b) a := by
  by_cases hi : i < a.card
  case neg =>
    have no : ∀ h, effect i h a = h := by
      intro h
      cases h <;> simp [effect,applyWrite,hi]
    rw [no,no]
  by_cases hj : j < b.card
  case neg =>
    have no : ∀ h, effect j h b = h := by
      intro h
      cases h <;> simp [effect,applyWrite,hj]
    rw [no,no]
  cases s with
  | none => rfl
  | some m =>
    have ax : ∀ x ∈ a.bases, x+i ≠ b.dst+j :=
      fun _ hx => lanes_disjoint ok ha hb hx (List.mem_cons_self ..) hi hj ne
    have by' : ∀ y ∈ b.bases, y+j ≠ a.dst+i :=
      fun _ hy => lanes_disjoint ok hb ha hy (List.mem_cons_self ..) hj hi (Ne.symm ne)
    simp only [effect,Option.bind_some,value_update hi,value_update hj]
    cases ea : nextValue i a m <;> cases eb : nextValue j b m <;>
      simp only [Option.map_some,Option.map_none,Option.bind_some,Option.bind_none,
        next_elsewhere _ _ m _ _ ax, next_elsewhere _ _ m _ _ by',ea,eb]
    exact congrArg some (replace_commute m _ _ (ax _ (List.mem_cons_self ..)))

def lane (ws : List Write) (s : State) (i : Word) : State := ws.foldl (effect i) s

theorem lane_spec (ws : List Write) (s : State) (i : Word) :
    lane ws s i = s.bind (fun h => ws.foldlM (applyWrite i) h) := by
  induction ws generalizing s with
  | nil => cases s <;> rfl
  | cons w ws ih =>
    change lane ws (effect i s w) i = _
    rw [ih]
    cases s <;> rfl

theorem effect_lane {d : Dispatch} (ok : d.valid = true)
    {w : Write} (hw : w ∈ d.writes) {ws : List Write} (sub : ws ⊆ d.writes)
    {i j : Word} (ne : i ≠ j) (s : State) :
    effect j (lane ws s i) w = lane ws (effect j s w) i := by
  induction ws generalizing s with
  | nil => rfl
  | cons a ws ih =>
    simp only [lane,List.foldl_cons]
    rw [← writes_commute ok (sub (List.mem_cons_self ..)) hw ne]
    exact ih (fun _ h => sub (List.mem_cons_of_mem a h)) _

theorem lanes_commute {d : Dispatch} (ok : d.valid = true) (i j : Word) (s : State) :
    lane d.writes (lane d.writes s i) j = lane d.writes (lane d.writes s j) i := by
  by_cases h : i = j
  · subst i
    rfl
  suffices ∀ ws ⊆ d.writes, ∀ x, lane ws (lane d.writes x i) j = lane d.writes (lane ws x j) i from
    this _ (fun _ e => e) s
  intro ws
  induction ws with
  | nil => intros; rfl
  | cons a ws ih =>
    intro sub x
    change lane ws (effect j (lane d.writes x i) a) j = lane d.writes (lane ws (effect j x a) j) i
    rw [effect_lane ok (sub (List.mem_cons_self ..)) (fun _ e => e) h]
    exact ih (fun _ e => sub (List.mem_cons_of_mem _ e)) _

theorem issue_eq (d : Dispatch) (ids : List Word) (m : Heap) :
    issue d ids m = ids.foldl (lane d.writes) (some m) := by
  have lift : ∀ xs : List Word, ∀ s : State,
      xs.foldl (lane d.writes) s = s.bind (issue d xs ·) := by
    intro xs
    induction xs with
    | nil => intro s; cases s <;> rfl
    | cons i xs ih =>
      intro s
      rw [List.foldl_cons, ih, lane_spec]
      cases s <;> rfl
  rw [lift]
  rfl

theorem any_order {d : Dispatch} (ok : d.valid = true) (m : Heap) {xs ys : List Word}
    (perm : xs.Perm ys) : issue d xs m = issue d ys m := by
  rw [issue_eq, issue_eq]
  exact perm.foldl_eq' (fun i _ j _ => lanes_commute ok i j) _

def column (ids : List Word) (s : State) (w : Write) : State :=
  ids.foldl (fun h i => effect i h w) s

theorem lane_column {d : Dispatch} (ok : d.valid = true)
    {w : Write} (hw : w ∈ d.writes) {ws : List Write} (sub : ws ⊆ d.writes)
    (i : Word) {ids : List Word} (outside : i ∉ ids) (s : State) :
    column ids (lane ws s i) w = lane ws (column ids s w) i := by
  induction ids generalizing s with
  | nil => rfl
  | cons j ids ih =>
    simp only [List.mem_cons, not_or] at outside
    change column ids (effect j (lane ws s i) w) w = lane ws (column ids (effect j s w) w) i
    rw [effect_lane ok hw sub outside.1]
    exact ih outside.2 _

theorem issue_columns {d : Dispatch} (ok : d.valid = true) (m : Heap)
    {ids : List Word} (unique : ids.Nodup) :
    issue d ids m = d.writes.foldl (column ids) (some m) := by
  rw [issue_eq]
  suffices ∀ ws ⊆ d.writes, ∀ s, ids.foldl (lane ws) s = ws.foldl (column ids) s from
    this _ (fun _ h => h) _
  intro ws sub s
  induction ws generalizing s with
  | nil =>
    clear unique
    induction ids <;> simp_all only [List.foldl_cons, List.foldl_nil, lane]
  | cons w ws ih =>
    have tail : ws ⊆ d.writes := fun _ h => sub (List.mem_cons_of_mem _ h)
    rw [List.foldl_cons, ← ih tail]
    clear ih
    induction ids generalizing s with
    | nil => rfl
    | cons i ids ih =>
      obtain ⟨out, nodup⟩ := List.nodup_cons.mp unique
      rw [List.foldl_cons, ih nodup, List.foldl_cons]
      change ids.foldl (lane ws) (column ids (lane ws (effect i s w) i) w) = _
      rw [lane_column ok (sub (List.mem_cons_self ..)) tail i out]
      rfl

def grid (n : Nat) := (List.range n).map (BitVec.ofNat 32)

theorem index32 {i : Nat} (lt : i < 2^32) : (BitVec.ofNat 32 i).toNat = i := by
  rw [BitVec.toNat_ofNat, Nat.mod_eq_of_lt lt]

theorem grid_unique {n : Nat} (hn : n ≤ 2^32) : (grid n).Nodup := by
  unfold grid List.Nodup
  apply List.pairwise_map.mpr
  refine List.Pairwise.imp_of_mem ?_ List.nodup_range
  intro i j hi hj diff eq
  have e := congrArg BitVec.toNat eq
  rw [index32 (Nat.lt_of_lt_of_le (List.mem_range.mp hi) hn),
      index32 (Nat.lt_of_lt_of_le (List.mem_range.mp hj) hn)] at e
  contradiction

def sweep (s : State) (w : Write) : State := column (grid w.card.toNat) s w

theorem full_grid {n : Nat} {w : Write} (covers : w.card.toNat ≤ n) (hn : n ≤ 2^32)
    (s : State) : column (grid n) s w = sweep s w := by
  have shape : grid n = grid w.card.toNat ++
      ((List.range (n-w.card.toNat)).map (fun j => BitVec.ofNat 32 (w.card.toNat+j))) := by
    unfold grid
    conv => lhs; rw [← Nat.add_sub_of_le covers, List.range_add, List.map_append, List.map_map]
    rfl
  unfold sweep column
  rw [shape,List.foldl_append]
  suffices ∀ ys : List Word, (∀ y ∈ ys, w.card ≤ y) →
      ∀ x, ys.foldl (fun h i => effect i h w) x = x by
    apply this
    intro y hy
    obtain ⟨j,hj,rfl⟩ := List.mem_map.mp hy
    rw [List.mem_range] at hj
    rw [BitVec.le_def, index32 (by omega)]
    omega
  intro ys
  induction ys with
  | nil => intros; rfl
  | cons y ys ih =>
    intro outside x
    rw [List.foldl_cons, ih (fun _ hy => outside _ (List.mem_cons_of_mem _ hy))]
    have h : ¬ y < w.card := fun lt => Nat.not_lt_of_le (outside y (List.mem_cons_self ..)) lt
    cases x <;> simp [effect,applyWrite,h]

theorem dispatch_refines {d : Dispatch} (ok : d.valid = true) (m : Heap)
    {ids : List Word} (order : ids.Perm (grid (256*d.groups))) :
    issue d ids m = d.writes.foldl sweep (some m) := by
  have valid := ok
  simp only [Dispatch.valid, Bool.and_eq_true, List.all_eq_true, decide_eq_true_eq] at valid
  have hn : 256*d.groups ≤ 2^32 := by omega
  rw [any_order ok _ order, issue_columns ok m (grid_unique hn)]
  suffices ∀ ws ⊆ d.writes, ∀ s,
      ws.foldl (column (grid (256*d.groups))) s = ws.foldl sweep s from this _ (fun _ h => h) _
  intro ws
  induction ws with
  | nil => intros; rfl
  | cons w ws ih =>
    intro sub s
    have fit := (valid.2 w (sub (List.mem_cons_self ..))).1.1.2
    rw [List.foldl_cons, full_grid fit hn, List.foldl_cons]
    exact ih (fun _ h => sub (List.mem_cons_of_mem _ h)) _

inductive Orders : List Dispatch → List (List Word) → Prop
  | nil : Orders [] []
  | pass {d : Dispatch} {ids ds orders} :
      List.Perm ids (grid (256*d.groups)) → Orders ds orders → Orders (d::ds) (ids::orders)

theorem Orders.length {ds orders} (ord : Orders ds orders) : orders.length = ds.length := by
  induction ord with
  | nil => rfl
  | pass _ _ ih => exact congrArg Nat.succ ih

theorem natural (ds : List Dispatch) :
    Orders ds (ds.map (fun d => grid (256*d.groups))) := by
  induction ds with
  | nil => exact .nil
  | cons d ds ih => exact .pass (.refl _) ih

theorem sweep_dead (ws : List Write) : ws.foldl sweep none = none := by
  induction ws with
  | nil => rfl
  | cons w ws ih =>
    have dead : sweep none w = none := by
      unfold sweep column
      generalize grid w.card.toNat = ids
      induction ids with
      | nil => rfl
      | cons _ _ h => exact h
    rw [List.foldl_cons,dead,ih]

theorem linearize {ds orders} (ord : Orders ds orders)
    (ok : ds.all Dispatch.valid = true) (m : Heap) :
    schedule ds orders m = (ds.flatMap Dispatch.writes).foldl sweep (some m) := by
  induction ord generalizing m with
  | nil => rfl
  | @pass d ids ds orders perm _ ih =>
    rw [List.all_cons, Bool.and_eq_true] at ok
    rw [schedule, dispatch_refines ok.1 m perm, List.flatMap_cons, List.foldl_append]
    cases d.writes.foldl sweep (some m) with
    | none => exact (sweep_dead _).symm
    | some next => exact ih ok.2 next

theorem decoded_columns (p : Program) (ok : p.valid = true) (m : Heap)
    {orders : List (List Word)} (ord : Orders p.passes orders) :
    (decodeWgslText (emitWgslText p.shader)).bind (fun sh =>
      execute sh.entries (orders ++ (if p.advanceTick then [[0]] else [])) m) =
    ((p.passes.flatMap Dispatch.writes).foldl sweep (some m)).bind (tickIf p.advanceTick) := by
  rw [decoded_refines _ _ _ ord.length, linearize ord ok]

end WrelaVerify.Shader
