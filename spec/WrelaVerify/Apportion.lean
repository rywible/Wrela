/- S3 simultaneous integer apportionment. Ranking counts strictly larger
   residual keys, matching the comparator network in world_regions.Wrela. -/
import Std

namespace WrelaVerify.Apportion

def rank (keys : List Nat) (x : Nat) := keys.countP (x < ·)

theorem rank_lt {keys : List Nat} {x : Nat} (hx : x ∈ keys) :
    rank keys x < keys.length := by
  have h : rank keys x ≤ keys.length := List.countP_le_length
  have ne : rank keys x ≠ keys.length := by
    intro eq
    have bad := List.countP_eq_length.mp eq x hx
    simp at bad
  omega

private theorem reverse {keys : List Nat} {x y : Nat} (hy : y ∈ keys) (h : x < y) :
    rank keys y < rank keys x := by
  obtain ⟨l,r,rfl⟩ := List.append_of_mem hy
  have mono (t : List Nat) : rank t y ≤ rank t x := by
    apply List.countP_mono_left
    intro k _ gt
    simp at gt ⊢
    omega
  have a := mono l
  have b := mono r
  simp [rank,List.countP_append,h] at *
  omega

theorem ranks {ks : List Nat} (ok : ks.Nodup) :
    (ks.map (rank ks)).Perm (List.range ks.length) := by
  have valid : ks.map (rank ks) ⊆ List.range ks.length := by
    intro r hr
    obtain ⟨x,hx,rfl⟩ := List.mem_map.mp hr
    exact List.mem_range.mpr (rank_lt hx)
  have distinct : (ks.map (rank ks)).Nodup := by
    apply List.pairwise_map.mpr
    apply ok.imp_of_mem
    intro x y hx hy diff
    rcases Nat.lt_or_gt_of_ne diff with h|h
    · exact Nat.ne_of_gt (reverse hy h)
    · exact Nat.ne_of_lt (reverse hx h)
  rw [List.perm_ext_iff_of_nodup distinct List.nodup_range]
  intro r
  refine ⟨fun h => valid h,fun h => ?_⟩
  apply Classical.byContradiction
  intro absent
  have small := (List.nodup_cons.mpr ⟨absent,distinct⟩).length_le_of_subset
    (show r :: ks.map (rank ks) ⊆ List.range ks.length from by
      intro j hj
      rcases List.mem_cons.mp hj with eq|mem
      · exact eq.symm ▸ h
      · exact valid mem)
  simp at small
  omega

private theorem below (n b : Nat) :
    (List.range n).countP (· < b) = min n b := by
  induction n with
  | zero => simp
  | succ n ih =>
    rw [List.range_succ,List.countP_append,ih]
    simp [List.countP_cons]
    split <;> omega

theorem awarded (b : Nat) {ks : List Nat} (ok : ks.Nodup) (enough : b ≤ ks.length) :
    ks.countP (fun k => rank ks k < b) = b := by
  have eq := (ranks ok).countP_eq (· < b)
  rw [List.countP_map,below,Nat.min_eq_right enough] at eq
  exact eq

structure Claim where
  request : Nat
  priority : Nat
  deriving Repr, DecidableEq

def clean (xs : List Claim) :=
  (xs.map (·.priority)).Nodup ∧ ∀ a ∈ xs, a.priority < 4

def total (xs : List Claim) := (xs.map (·.request)).sum
def base (f b : Nat) (x : Claim) := x.request*b / f
def residual (f b : Nat) (x : Claim) := x.request*b % f
def score (f b : Nat) (x : Claim) := 4*residual f b x + (3-x.priority)
def keys (xs : List Claim) (b : Nat) := xs.map (score (total xs) b)
def spare (xs : List Claim) (b : Nat) := b - (xs.map (base (total xs) b)).sum
def wins (xs : List Claim) (b : Nat) (x : Claim) : Bool :=
  decide (0 < residual (total xs) b x) &&
    decide (rank (keys xs b) (score (total xs) b x) < spare xs b)

def amount (xs : List Claim) (b : Nat) (x : Claim) : Nat :=
  if total xs = 0 then 0 else
    base (total xs) b x + if wins xs b x then 1 else 0

private theorem distinct (b : Nat) {xs : List Claim} (good : clean xs) :
    (keys xs b).Nodup := by
  apply List.pairwise_map.mpr
  apply (List.pairwise_map.mp good.1).imp_of_mem
  intro x y hx hy diff
  have a := good.2 x hx
  have d := good.2 y hy
  change x.priority ≠ y.priority at diff
  unfold score
  omega

theorem split_total (f b : Nat) (xs : List Claim) :
    (xs.map (residual f b)).sum + f*(xs.map (base f b)).sum = total xs*b := by
  induction xs with
  | nil => simp [total]
  | cons x xs ih =>
    have v := Nat.mod_add_div (x.request*b) f
    simp only [total,base,residual,List.map_cons,List.sum_cons,Nat.mul_add,Nat.add_mul] at ih ⊢
    omega

private theorem room {f : Nat} (hf : 0 < f) (b : Nat) (xs : List Claim) :
    (xs.map (residual f b)).sum ≤ f * xs.countP (fun x => 0 < residual f b x) := by
  induction xs with
  | nil => simp
  | cons x xs ih =>
    have lt : residual f b x < f := Nat.mod_lt _ hf
    rw [List.map_cons,List.sum_cons,List.countP_cons,Nat.mul_add]
    simp only [decide_eq_true_eq]
    split <;> simp only [Nat.mul_one,Nat.mul_zero] <;> omega

theorem remainder_budget (xs : List Claim) (b : Nat) (pos : 0 < total xs) :
    (xs.map (base (total xs) b)).sum ≤ b ∧
    spare xs b ≤ xs.countP (fun x => 0 < residual (total xs) b x) := by
  have h := split_total (total xs) b xs
  have hr := room pos b xs
  constructor
  · apply Nat.le_of_mul_le_mul_left _ pos
    omega
  · apply Nat.le_of_mul_le_mul_left _ pos
    rw [spare,Nat.mul_sub]
    omega

theorem winner_positive {xs : List Claim} {b : Nat} (pos : 0 < total xs) (x : Claim)
    (h : rank (keys xs b) (score (total xs) b x) < spare xs b) :
    0 < residual (total xs) b x := by
  by_cases ht : 0 < residual (total xs) b x
  · exact ht
  have small := (remainder_budget xs b pos).2
  have le : xs.countP (fun y => 0 < residual (total xs) b y) ≤
      rank (keys xs b) (score (total xs) b x) := by
    rw [rank,keys,List.countP_map]
    apply List.countP_mono_left
    intro y _ hp
    simp [score] at hp ⊢
    exact decide_eq_true (by omega)
  omega

theorem within {xs : List Claim} {b : Nat} (budget : b ≤ total xs) (x : Claim) :
    amount xs b x ≤ x.request := by
  unfold amount
  split
  · exact Nat.zero_le _
  · rename_i nonzero
    have h := Nat.mod_add_div (x.request*b) (total xs)
    have pay : x.request*b ≤ total xs*x.request := by
      rw [Nat.mul_comm x.request]
      exact Nat.mul_le_mul_right _ budget
    apply Nat.le_of_mul_le_mul_left _ (Nat.pos_of_ne_zero nonzero)
    rw [Nat.mul_add]
    unfold base
    split
    · rename_i yes
      simp only [wins,Bool.and_eq_true,decide_eq_true_eq] at yes
      have rem := yes.1
      unfold residual at rem
      rw [Nat.mul_one]
      have strict : total xs*(x.request*b/total xs) < total xs*x.request := by omega
      have lt := Nat.lt_of_mul_lt_mul_left strict
      rw [← Nat.mul_succ]
      exact Nat.mul_le_mul_left _ lt
    · rw [Nat.mul_zero]
      omega

private theorem withBonus (xs : List Claim) (b : Nat) (pos : 0 < total xs)
    (l : List Claim) : (l.map (amount xs b)).sum =
      (l.map (base (total xs) b)).sum + l.countP (wins xs b) := by
  induction l with
  | nil => simp
  | cons x l ih =>
    rw [List.map_cons,List.sum_cons,amount,ite_eq_right (Nat.ne_of_gt pos),
        List.countP_cons,List.map_cons,List.sum_cons,ih]
    omega

theorem progress {xs : List Claim} (good : clean xs) (b : Nat) (budget : b ≤ total xs) :
    (xs.map (amount xs b)).sum = b := by
  by_cases zero : total xs = 0
  · have h : b = 0 := by omega
    have allZero : amount xs b = fun _ => 0 := by funext x; simp [amount,zero]
    rw [allZero,h]
    clear allZero good budget zero
    induction xs <;> simp_all
  have pos := Nat.pos_of_ne_zero zero
  obtain ⟨floors,left⟩ := remainder_budget xs b pos
  have bound : spare xs b ≤ (keys xs b).length := by
    simp only [keys,List.length_map]
    exact Nat.le_trans left List.countP_le_length
  have eq := awarded (spare xs b) (distinct b good) bound
  have same : wins xs b = (fun k => decide (rank (keys xs b) k < spare xs b)) ∘
      score (total xs) b := by
    funext x
    by_cases h : rank (keys xs b) (score (total xs) b x) < spare xs b
    · simp [Function.comp,wins,h,winner_positive pos x h]
    · simp [Function.comp,wins,h]
  unfold keys at eq
  rw [List.countP_map] at eq
  rw [withBonus xs b pos,same,keys,eq,spare]
  omega

def ahead (mine other r offset : Nat) : Nat :=
  if other > mine ∨ (other = mine ∧ (r+offset)%4 < r) then 1 else 0

def grant (a b c d spare priority : Nat) :=
  let r := priority % 4
  let earlier := ahead a b r 1 + ahead a c r 2 + ahead a d r 3
  if 0 < a ∧ earlier < spare then 1 else 0

def four (a b c d priority : Nat) : List Claim :=
  [⟨a,priority%4⟩,⟨b,(priority+1)%4⟩,⟨c,(priority+2)%4⟩,⟨d,(priority+3)%4⟩]

theorem four_clean (a b c d r : Nat) : clean (four a b c d r) := by
  simp [clean,four]
  omega

private theorem comparator (f b a x priority n : Nat) :
    (if decide (score f b ⟨a,priority%4⟩ < score f b ⟨x,(priority+n)%4⟩) then 1 else 0)
      = ahead (a*b%f) (x*b%f) (priority%4) n := by
  simp only [ahead]
  have eq : (priority%4+n)%4 = (priority+n)%4 := by omega
  rw [eq]
  apply ite_congr _ (fun _ => rfl) (fun _ => rfl)
  apply propext
  rw [decide_eq_true_eq]
  simp only [score,residual]
  omega

/-- The three cyclic comparisons, including the local tie key, return
    exactly the number of competing scores ahead of this face. -/
theorem count_ahead (a b c d r f pay : Nat) :
    rank ((four a b c d r).map (score f pay)) (score f pay ⟨a,r%4⟩) =
    ahead (a*pay%f) (b*pay%f) (r%4) 1 +
    ahead (a*pay%f) (c*pay%f) (r%4) 2 +
    ahead (a*pay%f) (d*pay%f) (r%4) 3 := by
  simp only [rank,four,List.map_cons,List.map_nil,List.countP_cons,List.countP_nil,
    Nat.lt_irrefl,decide_false,Bool.false_eq_true,ite_false,Nat.add_zero,Nat.zero_add]
  rw [comparator,comparator,comparator]
  omega

theorem face (a b c d r pay : Nat) :
    let xs := four a b c d r
    let f := total xs
    let priority := r%4
    let p := if 0 < f then f else 1
    amount xs pay ⟨a,priority⟩ = a*pay/p +
      grant (a*pay%p) (b*pay%p) (c*pay%p) (d*pay%p) (spare xs pay) r := by
  dsimp only
  by_cases h : total (four a b c d r) = 0
  · have ha : a = 0 := by simp [four,total] at h; omega
    simp [amount,ha,grant,four,total] at *
    omega
  have ht := Nat.pos_of_ne_zero h
  simp [amount,h,ht,base,wins,grant,keys,count_ahead,residual]
  apply ite_congr _ (fun _ => rfl) (fun _ => rfl)
  apply propext
  exact and_congr decide_eq_true_iff Iff.rfl

/-- Both source and receiver call this rule on one complete snapshot.
    Count only actual paired debits and arrivals, never a vacant slot
    anticipated from a proposal. -/
theorem reservation (xs : List Claim) (ok : clean xs) (available : Nat) :
    let b := min available (total xs)
    (xs.map (amount xs b)).sum = b ∧ (∀ x ∈ xs, amount xs b x ≤ x.request) ∧
    (available > 0 → total xs > 0 → (xs.map (amount xs b)).sum > 0) := by
  dsimp only
  have le := Nat.min_le_right available (total xs)
  rw [progress ok _ le]
  exact ⟨rfl,fun x _ => within le x,by omega⟩

theorem accepted_bounds {available incoming outgoing limit : Nat}
    (fits : available ≤ limit) (src : outgoing ≤ available)
    (dst : incoming ≤ limit - available) :
    available - outgoing + incoming ≤ limit ∧
      available - outgoing + incoming + outgoing = available + incoming := by omega

theorem rotate (a b c d r : Nat) :
    (four a b c d r).Perm (four b c d a (r+1)) := by
  have eq : (r+1+3)%4 = r%4 := by omega
  unfold four
  rw [eq]
  exact List.perm_append_comm (α := Claim) (l₁ := [⟨a,r%4⟩]) (l₂ := [⟨b,(r+1)%4⟩,
    ⟨c,(r+2)%4⟩,⟨d,(r+3)%4⟩])

theorem invariant {xs ys : List Claim} (p : xs.Perm ys) (b : Nat) (x : Claim) :
    amount xs b x = amount ys b x := by
  have ht : total xs = total ys := (p.map _).sum_nat
  have hk : (keys xs b).Perm (keys ys b) := by
    unfold keys
    rw [ht]
    exact p.map _
  have hs : spare xs b = spare ys b := by
    unfold spare
    rw [ht,(p.map _).sum_nat]
  unfold amount wins rank
  rw [ht,hs,hk.countP_eq]

/-- A lane computes the same residual by subtraction. The zero-total
    branch uses one as denominator and pays zero. -/
theorem subtract_residual {a f pay : Nat} (h : pay ≤ f) :
    let p := if 0 < f then f else 1
    a*pay - a*pay/p*f = a*pay%p := by
  by_cases zero : f = 0
  · simp [zero,show pay = 0 by omega]
  simp only [ite_eq_left (Nat.pos_of_ne_zero zero)]
  rw [Nat.mul_comm _ f]
  have := Nat.mod_add_div (a*pay) f
  omega

theorem pipe_width {a b c d pay : Nat}
    (ha : a ≤ 192) (hb : b ≤ 192) (hc : c ≤ 192) (hd : d ≤ 192)
    (budget : pay ≤ a+b+c+d) :
    a+b+c+d ≤ 768 ∧ a*pay ≤ 147456 ∧ a*pay < 2^31 := by
  have := Nat.mul_le_mul ha (show pay ≤ 768 by omega)
  omega

/-- A signed negative direction minus turn still selects the low two
    bits modulo four in a 32-bit word. -/
theorem mask (i : Int) :
    (BitVec.ofInt 32 i &&& 3).toNat = (i%4).toNat := by
  rw [BitVec.toNat_and,BitVec.toNat_ofInt]
  change ((i % 4294967296).toNat &&& 2^2 - 1) = _
  rw [Nat.and_two_pow_sub_one_eq_mod]
  omega

theorem offset (direction turn : Nat) :
    (BitVec.ofInt 32 ((direction:Int) - (turn%4 : Nat)) &&& 3).toNat =
      ((4 - turn%4) + direction) % 4 := by
  rw [mask]
  omega

end WrelaVerify.Apportion
