/- A simultaneous flux proposal may only spend a source's original
   inventory. At every ordered prefix, every remaining debit still fits
   even if no incoming edge ever contributes. -/
import WrelaVerify.LedgerRead

namespace WrelaVerify.Conduction
open WrelaCore WrelaLang Ledger Projection

abbrev Edges := List (Nat × Nat)

def pending (es : Edges) (i : Nat) : Nat := es.countP (fun e => e.1 == i)

def degree (topo : Topology) : Bool :=
  (List.range topo.space.card).all fun u =>
    (neighborList topo.space topo.radius topo.boundary u).length ≤ 32

private theorem pending_flat (ns : Nat → List Nat) (xs : List Nat) (i : Nat)
    (unique : xs.Nodup) :
    pending (xs.flatMap fun u => (ns u).map fun v => (u,v)) i =
      if i ∈ xs then (ns i).length else 0 := by
  induction xs with
  | nil => simp [pending]
  | cons x xs ih =>
    obtain ⟨fresh,tail⟩ := List.nodup_cons.mp unique
    simp only [pending,List.flatMap_cons,List.countP_append,List.mem_cons]
    have eq := ih tail
    unfold pending at eq
    rw [eq]
    by_cases same : x = i
    · subst x
      rw [List.countP_eq_length.mpr (by
        intro e mem
        obtain ⟨j,_,rfl⟩ := List.mem_map.mp mem
        exact beq_self_eq_true i)]
      simp [fresh]
    · rw [List.countP_eq_zero.mpr (by
        intro e mem
        obtain ⟨j,_,rfl⟩ := List.mem_map.mp mem
        exact fun bad => same (beq_iff_eq.mp bad))]
      simp [Ne.symm same]

theorem degree_sound (topo : Topology) (ok : degree topo = true) (i : Nat) :
    pending (edgeList topo.space topo.radius topo.boundary) i ≤ 32 := by
  unfold edgeList
  rw [pending_flat (neighborList topo.space topo.radius topo.boundary) _ _ List.nodup_range]
  split
  · exact of_decide_eq_true (List.all_eq_true.mp ok i (by assumption))
  · decide

def due (lay : SoaLayout) (prior : Mem) (es : Edges) (k : Key) : Int :=
  (pending es k.2 : Int) * (amount lay prior k / 32)

structure Reserved (lay : SoaLayout) (ks : List Key) (prior m : Mem) (es : Edges) : Prop where
  safe : Safe lay ks m
  enough : ∀ k ∈ ks, due lay prior es k ≤ amount lay m k

variable {lay : SoaLayout} {ks : List Key} {m prev a b : Mem} {es : Edges}

theorem due_start (topo : Topology) (ok : degree topo = true) (s : Safe lay ks m) :
    Reserved lay ks m m (edgeList topo.space topo.radius topo.boundary) := by
  refine ⟨s,fun k hk => ?_⟩
  have lo := s.nonneg k hk
  have h : (pending (edgeList topo.space topo.radius topo.boundary) k.2 : Int) ≤ 32 :=
    Int.ofNat_le.mpr (degree_sound topo ok k.2)
  exact Int.le_trans (Int.mul_le_mul_of_nonneg_right h
    (Int.ediv_nonneg lo (show (0 : Int) ≤ 32 by decide))) (by omega)

theorem Reserved.frame (h : Reserved lay ks prev a es) (eq : Agrees (view lay ks) a b) :
    Reserved lay ks prev b es := by
  refine ⟨(h.safe.congr eq).1,fun k hk => ?_⟩
  have step := h.enough k hk
  unfold amount at step ⊢
  rw [eq.get _ (List.mem_map_of_mem hk)] at step
  exact step

theorem due_cons (lay : SoaLayout) (prev : Mem) (es : Edges) (k : Key) (i j : Nat) :
    due lay prev ((i,j)::es) k =
      due lay prev es k + if i = k.2 then amount lay prev k / 32 else 0 := by
  unfold due pending
  rw [List.countP_cons]
  by_cases hi : i = k.2 <;> simp [hi,Int.add_mul]

theorem Reserved.pay {i j : Nat} {name : String} {q : Int}
    (h : Reserved lay ks prev m ((i,j)::es)) (p : Safe lay ks prev) (valid : Valid lay ks)
    (hi : (name,i) ∈ ks) (hj : (name,j) ∈ ks) (diff : i ≠ j)
    (lo : 0 ≤ q) (cap : q ≤ amount lay prev (name,i) / 32) :
    let debit := amount lay m (name,i) - q
    let credit := amount lay m (name,j) + q
    let done := deposit lay (deposit lay m (name,i) debit) (name,j) credit
    0 ≤ debit ∧ debit ≤ ceiling ∧ 0 ≤ credit ∧ credit ≤ ceiling ∧
      Reserved lay ks prev done es ∧ Conserved lay ks m done := by
  have left := h.enough _ hi
  rw [due_cons,ite_eq_left rfl] at left
  have remaining : 0 ≤ due lay prev es (name,i) :=
    Int.mul_nonneg (Int.natCast_nonneg _) (Int.ediv_nonneg (p.nonneg _ hi) (by decide))
  have ne : (name,i) ≠ (name,j) := by simp [diff]
  obtain ⟨_,_,a,b,c,d,s,t,here,there⟩ :=
    h.safe.transfer valid hi hj ne lo (Int.le_trans cap (by omega))
  refine ⟨a,b,c,d,⟨s,fun k hk => ?_⟩,s,t⟩
  by_cases first : (name,i) = k
  · subst k
    rw [here]
    omega
  have orig := h.enough k hk
  rw [due_cons] at orig
  have room : due lay prev es k ≤ amount lay m k := by
    have nonneg := p.nonneg _ hk
    split at orig <;> omega
  by_cases last : (name,j) = k
  · subst k
    rw [there]
    omega
  rw [amount_else valid hj hk last,amount_else valid hi hk first]
  exact room

end WrelaVerify.Conduction
