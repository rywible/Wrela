import WrelaVerify.TwinHistory

/- Test only the inputs to one owner's policy. Compare actual bytes at
   entry to that policy in both schedules. Stop on the first unequal
   delivery. No equality test on the output state is needed. -/
namespace WrelaVerify.Twin
open WrelaLang WrelaCore Projection

def finish (p : TypedDeclProg) (lay : SoaLayout) (m entry : Mem) : Mem :=
  let k := policySlot p
  let tick := tickOf m
  let tail := runDynamics p lay tick (p.dynamics.drop k) entry (p.dynamics.take k).length
  commit (refreshHoldSlots 1024 p (typesOf p) lay tail tick false) tick

theorem finish_entry (p : TypedDeclProg) (lay : SoaLayout) (m : Mem) :
    finish p lay m (atEntry p lay (policySlot p) m) = (evalDeclStep p lay m).1 := by
  have whole : runDynamics p lay (tickOf m) p.dynamics m 0 =
      runDynamics p lay (tickOf m) (p.dynamics.drop (policySlot p))
        (atEntry p lay (policySlot p) m) (p.dynamics.take (policySlot p)).length := by
    conv => lhs; arg 4; rw [← List.take_append_drop (policySlot p) p.dynamics]
    rw [dynamics_append,Nat.zero_add]
    rfl
  rw [split_tick,whole]
  rfl

def scanUntil (p q : TypedDeclProg) (l r : SoaLayout) (i : Nat) :
    Nat → Nat → Mem → Mem → Nat
  | 0,j,_,_ => j
  | n+1,j,a,b =>
    let left := atEntry p l (policySlot p) a
    let right := atEntry q r (policySlot q) b
    if equalOn (packets p l i) left right then
      if n = 0 then j+1 else
        scanUntil p q l r i n (j+1) (finish p l a left) (finish q r b right)
    else j

theorem scan_step (p q : TypedDeclProg) (l r : SoaLayout) (i n j : Nat) (a b : Mem) :
    scanUntil p q l r i (n+1) j a b =
    if equalOn (packets p l i) (atEntry p l (policySlot p) a) (atEntry q r (policySlot q) b)
    then scanUntil p q l r i n (j+1) (evalDeclStep p l a).1 (evalDeclStep q r b).1
    else j := by
  rw [scanUntil]
  rw [finish_entry,finish_entry]
  cases n <;> simp only [scanUntil.eq_1,↓reduceIte,Nat.succ_ne_zero]

def matched (p q : TypedDeclProg) (l r : SoaLayout) (i n : Nat) :=
  scanUntil p q l r i n 0 (initDeclMem p l) (initDeclMem q r)

def Same (p q : TypedDeclProg) (l r : SoaLayout) (i t : Nat) : Prop :=
  Agrees (packets p l i) (boundary p l t) (boundary q r t)

theorem advance (p : TypedDeclProg) (lay : SoaLayout) (t : Nat) :
    stateAt p lay (t+1) = (evalDeclStep p lay (stateAt p lay t)).1 :=
  last_step p lay _ t

theorem interval (p q : TypedDeclProg) (l r : SoaLayout) (i n j : Nat) :
    let k := scanUntil p q l r i n j (stateAt p l j) (stateAt q r j)
    j ≤ k ∧ k ≤ j+n ∧ (∀ t, j ≤ t → t < k → Same p q l r i t) ∧
      (k < j+n → ¬Same p q l r i k) := by
  induction n generalizing j with
  | zero =>
    simp [scanUntil]
    intros
    omega
  | succ n ih =>
    rw [scan_step]
    split
    · rename_i eq
      have first : Same p q l r i j := (equalOn_iff _ _ _).mp eq
      rw [← advance,← advance]
      specialize ih (j+1)
      dsimp only at ih ⊢
      obtain ⟨lo,hi,h,fault⟩ := ih
      refine ⟨by omega,by omega,?_,fun hk => fault (by omega)⟩
      intro t ge lt
      rcases Nat.eq_or_lt_of_le ge with rfl | ht
      · exact first
      · exact h t ht lt
    · rename_i ne
      exact ⟨Nat.le_refl _,by omega,fun t ge lt => False.elim (by omega),
        fun _ same => ne ((equalOn_iff _ _ _).mpr same)⟩

theorem exact_prefix (p q : TypedDeclProg) (l r : SoaLayout) (i n : Nat) :
    let k := matched p q l r i n
    k ≤ n ∧ Deliveries p q l r i k ∧ (k < n → ¬Same p q l r i k) := by
  have ⟨_,hi,delivered,bad⟩ := interval p q l r i n 0
  rw [Nat.zero_add] at hi bad
  exact ⟨hi,fun t ht => delivered t (Nat.zero_le _) ht,bad⟩

theorem replay (p q : TypedDeclProg) (l r : SoaLayout) (ok : certify p q l r)
    (i : Nat) (valid : i < ownerCount p l) (n : Nat) :
    Private p q l r i (matched p q l r i n) :=
  history p q l r ok i valid _ (exact_prefix p q l r i n).2.1

end WrelaVerify.Twin
