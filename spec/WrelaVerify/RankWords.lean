/- Exact arithmetic of an emitted register fragment. The precondition is
   the ordinary register equations for the actual containing op list. -/
import WrelaVerify.Ranking
import WrelaVerify.LineAccess
import WrelaIR.WordBlocks

namespace WrelaVerify.Rank
open WrelaIR WrelaIR.WordRegion LineRegs
open WordRegion.Ranking (Key)

structure Run where
  lane : Nat
  digit : Nat
  input : Nat → Columns
  s : Registers

def Follows (r : Run) : Nat → List WordOp → Prop
  | _, [] => True
  | n, op :: ops => some (r.s n) = result r.lane r.digit r.input r.s op ∧ Follows r (n+1) ops

def key (r : Run) (p : Key) : Entry := ((r.s p.1).toNat,(r.s p.2).toInt)

/-- Only the selected interval is straight line. An enclosing region
    can include loops before or after it, or execute the interval inside
    a loop. Use the register values at that execution of the interval. -/
def OnSegment (r : Run) (ops : List WordOp) (start count : Nat) : Prop :=
  ∀ i op, start ≤ i → i < start + count → ops[i]? = some op →
    result r.lane r.digit r.input r.s op = some (r.s i)

theorem segment (r : Run) (pre code post : List WordOp)
    (h : OnSegment r (pre ++ code ++ post) pre.length code.length) :
    Follows r pre.length code := by
  induction code generalizing pre with
  | nil => trivial
  | cons op ops ih =>
    rw [Follows]
    constructor
    · apply Eq.symm
      apply h _ _ (by omega) (by simp)
      rw [List.append_assoc,List.getElem?_append_right (by omega), Nat.sub_self]
      rfl
    · have rest : OnSegment r (pre ++ [op] ++ ops ++ post)
          (pre ++ [op]).length ops.length := by
        intro i o lo hi found
        simp only [List.length_append,List.length_cons,List.length_nil] at lo hi
        apply h i o (by omega) (by rw [List.length_cons]; omega)
        simpa [List.append_assoc] using found
      simpa using ih _ rest

theorem follows_append (r : Run) (base : Nat) (p q : List WordOp) :
    Follows r base (p ++ q) ↔ Follows r base p ∧ Follows r (base+p.length) q := by
  induction p generalizing base with
  | nil => simp [Follows]
  | cons op p ih =>
    rw [List.cons_append,Follows,Follows,ih,List.length_cons,
      show base + 1 + p.length = base + (p.length+1) by omega]
    exact and_assoc.symm

/-- Score comparison is signed. Index comparison is unsigned. Neither
    operation orders by the sign of a potentially overflowing difference. -/
theorem flag (a b i j : BitVec 32) :
    evalBinary .bor false (evalBinary .gt true a b)
      (evalBinary .band false (evalBinary .eq false a b) (evalBinary .lt false i j)) =
      if topKBetter (i.toNat,a.toInt) (j.toNat,b.toInt) then 1 else 0 := by
  by_cases eq : a = b
  · subst b
    by_cases idx : i.toNat < j.toNat <;> simp [evalBinary,topKBetter,idx]
  · have neq : a.toInt ≠ b.toInt := fun h => eq (BitVec.eq_of_toInt_eq h)
    by_cases higher : a.toInt > b.toInt <;>
      simp [evalBinary,topKBetter,eq,neq,higher]

theorem comparator (r : Run) (base : Nat) (p q : Key)
    (h : Follows r base (Ranking.compare base p q).ops) :
    let out := (Ranking.compare base p q).out
    (key r out.1, key r out.2) =
      if topKBetter (key r p) (key r q) then (key r p,key r q) else (key r q,key r p) := by
  simp only [Ranking.compare,Follows,result,Option.some.injEq] at h
  obtain ⟨gt,eq,lt,both,test,i,j,k,l,_⟩ := h
  have branch : r.s (base+4) = if topKBetter (key r p) (key r q) then 1 else 0 := by
    rw [test,gt,both,eq,lt]
    exact flag _ _ _ _
  cases win : topKBetter (key r p) (key r q) <;>
    simp only [win,Bool.false_eq_true,ite_false,ite_true] at branch ⊢ <;>
    simp [Ranking.compare,key,i,j,k,l,IndexedWord.choose,branch]

/-- Pushing the old head through an already ordered tail cannot change
    that sequence. Equality covers displaced entries with identical keys. -/
theorem sorted_front (x : Entry) {xs : List Entry} (ord : Sorted (x :: xs)) :
    topKInsert.go x xs = x :: xs := by
  induction xs generalizing x with
  | nil => rfl
  | cons y ys ih =>
    obtain ⟨hx,rest⟩ := List.pairwise_cons.mp ord
    rw [topKInsert.go]
    split
    · rfl
    · rename_i lose
      have le := hx y (by simp)
      have ge := Earlier.of_loss lose
      unfold Earlier at le ge
      have same : x = y := Prod.ext (by omega) (by omega)
      subst y
      rw [ih x rest]

theorem inserted (r : Run) (base : Nat) (p : Key) (xs : List Key)
    (ord : Sorted (xs.map (key r)))
    (h : Follows r base (Ranking.insert base p xs).ops) :
    (Ranking.insert base p xs).out.map (key r) =
      topKInsert.go (key r p) (xs.map (key r)) := by
  induction xs generalizing p base with
  | nil => rfl
  | cons x xs ih =>
    rw [List.map_cons] at ord
    have tail := (List.pairwise_cons.mp ord).2
    rw [Ranking.insert] at h ⊢
    obtain ⟨first,rest⟩ := (follows_append r base _ _).mp h
    have c := comparator r base p x first
    have next := ih _ _ tail rest
    simp only [List.map_cons,next,topKInsert.go]
    split at c
    · rename_i win
      obtain ⟨a,b⟩ := Prod.mk.inj c
      rw [ite_eq_left win,a,b]
      exact congrArg (List.cons _) (sorted_front _ ord)
    · rename_i lose
      obtain ⟨a,b⟩ := Prod.mk.inj c
      rw [ite_eq_right lose,a,b]

def score (r : Run) (p : Nat × Nat) : Entry := (p.1,(r.s p.2).toInt)

theorem selected (r : Run) (k base : Nat) (acc : List Key) (xs : List (Nat × Nat))
    (ord : Sorted (acc.map (key r))) (range : ∀ p ∈ xs, p.1 < 2^32)
    (h : Follows r base (Ranking.select k base acc xs).ops) :
    (Ranking.select k base acc xs).out.map (key r) =
      (xs.map (score r)).foldl (topKInsert k) (acc.map (key r)) := by
  induction xs generalizing base acc with
  | nil => rfl
  | cons p xs ih =>
    obtain ⟨i,s⟩ := p
    have fit := range (i,s) (by simp)
    rw [Ranking.select] at h ⊢
    simp only [List.cons_append,Follows,result,Option.some.injEq] at h
    obtain ⟨entry,code⟩ := h
    have value : key r (base,s) = score r (i,s) := by
      simp only [key,score,entry,BitVec.toNat_ofNat,Nat.mod_eq_of_lt fit]
    obtain ⟨first,rest⟩ := (follows_append r (base+1) _ _).mp code
    have step := inserted r (base+1) (base,s) acc ord first
    rw [value] at step
    have update : ((Ranking.insert (base+1) (base,s) acc).out.take k).map (key r) =
        topKInsert k (acc.map (key r)) (score r (i,s)) := by
      rw [List.map_take,step]
      rfl
    have next := ih _ _ (by rw [update]; exact step_sorted k ord _) (fun p hp =>
      range p (List.mem_cons_of_mem _ hp)) rest
    rw [update] at next
    exact next

def signed (r : Run) (i : Nat) : Int := (r.s i).toInt

theorem compiled (r : Run) (base k : Nat) (inputs : List Nat)
    (eight : inputs.length = 8)
    (h : Follows r base (Ranking.compile k base inputs).ops) :
    (Ranking.compile k base inputs).out.map (signed r) =
      ranked8 k (inputs.map (signed r)) := by
  let xs := (List.range inputs.length).zip inputs
  have small : ∀ p ∈ xs, p.1 < 2^32 := by
    intro ⟨i,j⟩ mem
    have hi := List.mem_range.mp (List.of_mem_zip mem).1
    exact Nat.lt_trans hi (by omega)
  simp only [Ranking.compile,Follows,result,Option.some.injEq] at h
  obtain ⟨padding,ops⟩ := h
  have eq := selected r k (base+1) [] xs (by simp [Sorted]) small ops
  have keys :
      ((Ranking.select k (base+1) [] xs).out.map Prod.fst).map
        (fun i => (r.s i).toNat) = selectTopK k (inputs.map (signed r)) := by
    rw [selectTopK,List.length_map,List.zip_map_right]
    simpa [Function.comp_def,key,score,xs,signed] using! congrArg (List.map Prod.fst) eq
  have nonneg (i : Nat) (hi : i ∈ (Ranking.select k (base+1) [] xs).out.map Prod.fst) :
      signed r i = Int.ofNat (r.s i).toNat := by
    have member := List.mem_map_of_mem (f := fun j => (r.s j).toNat) hi
    rw [keys] at member
    have bound := (winners _ _).2.2 _ member
    rw [List.length_map] at bound
    exact BitVec.toInt_eq_toNat_of_lt (by omega)
  have fill : signed r base = -1 := by
    unfold signed
    rw [padding]
    decide
  rw [ranked8, ← keys]
  simp only [Ranking.compile, List.map_append,List.map_replicate,fill]
  congr 1
  conv => rhs; rw [List.map_map]
  exact List.map_congr_left nonneg

theorem graph (r : Run) (g : Graph) (k : Nat) (inputs : List Nat) (post : List WordOp)
    (eight : inputs.length = 8)
    (h : OnSegment r ((Ranking.append g (Ranking.compile k g.ops.length inputs)).ops ++ post)
      g.ops.length (Ranking.compile k g.ops.length inputs).ops.length) :
    (Ranking.compile k g.ops.length inputs).out.map (signed r) =
      ranked8 k (inputs.map (signed r)) := by
  rw [Ranking.append_ops] at h
  exact compiled r _ _ _ eight (segment r _ _ _ h)

end WrelaVerify.Rank
