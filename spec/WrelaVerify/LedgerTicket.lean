import WrelaVerify.LedgerPass
import WrelaVerify.ScalarPattern

/- A checked ordered transfer can carry a stronger claim about the
   amount. The proof uses the evaluation path of the bound ticket, so
   certifying a similar expression at another site is insufficient. -/
namespace WrelaVerify.Ledger
open WrelaLang WrelaCore Projection

def ticket (src dst lane : String) (test : ScalarPattern.Test) : List TypedDynStmt → Bool
  | [.letS _ _ _ name rhs,.store _ _ _ a x .i32 debit,.store _ _ _ b y .i32 credit] =>
    decide (name ≠ lane ∧ a = src ∧ b = dst ∧ x = lane ∧ y = lane) &&
      test rhs && update false lane src name debit && update true lane dst name credit
  | _ => false

def move (lay : SoaLayout) (m : Mem) (src dst : Key) (q : Int) : Mem :=
  let mid := deposit lay m src (amount lay m src - q)
  deposit lay mid dst (amount lay m dst + q)

theorem move_size (lay : SoaLayout) (m : Mem) (src dst : Key) (q : Int) :
    FieldEffects.SameSize (move lay m src dst q) m :=
  (FieldEffects.SameSize.write _ _ _).trans (FieldEffects.SameSize.write _ _ _)

theorem move_keeps {ks : List Key} {src dst j : Key} {lay : SoaLayout}
    (v : Valid lay ks) (s : src ∈ ks) (d : dst ∈ ks) (k : j ∈ ks)
    (ns : src ≠ j) (nd : dst ≠ j) (m : Mem) (q : Int) :
    amount lay (move lay m src dst q) j = amount lay m j := by
  rw [move,amount_else v d k nd,amount_else v s k ns]

/-- The actual expression is evaluated with pc and rhs suffixes, before
    either store. The rest of the row sees the resulting lexical binding. -/
theorem ticket_exec {ctx : EvalCtx} {lane src dst : String} {i : Nat}
    {m : Mem} {ks : List Key} {chunk : List TypedDynStmt} {test : ScalarPattern.Test}
    (h : Here ctx lane i) (v : Valid ctx.lay ks) (s : Safe ctx.lay ks m)
    (fromKey : (src,i) ∈ ks) (toKey : (dst,i) ∈ ks) (diff : src ≠ dst)
    (ok : ticket src dst lane test chunk) (pc : Nat) (rest : List TypedDynStmt)
    (claim : Int → Prop)
    (compute : ∀ e, test e → ∃ q, 0 ≤ q ∧ q ≤ amount ctx.lay m (src,i) ∧ claim q ∧
      evalTypedExpr 1022 ((atPC ctx pc).childHold "rhs") m e = (.intV q,m)) :
    ∃ q name, 0 ≤ q ∧ q ≤ amount ctx.lay m (src,i) ∧ claim q ∧ name ≠ lane ∧
      runBody 1023 ctx m pc (chunk ++ rest) =
        runBody 1023 (ctx.pushLocal name (.intV q)) (move ctx.lay m (src,i) (dst,i) q)
          (pc+3) rest := by
  unfold ticket at ok
  split at ok <;> try contradiction
  rename_i sp ck sc name e asp ack asc a x debit bsp bck bsc b y credit
  simp only [Bool.and_eq_true,decide_eq_true_eq] at ok
  obtain ⟨⟨⟨⟨fresh,ea,eb,ex,ey⟩,matched⟩,minus⟩,plus⟩ := ok
  subst a b x y
  obtain ⟨q,lo,hi,property,eval⟩ := compute _ matched
  refine ⟨q,name,lo,hi,property,fresh,?_⟩
  let sub := atPC ctx pc
  have bound : evalTypedStmt 1023 sub m (.letS sp ck sc name e) =
      (sub.pushLocal name (.intV q),m) := by
    rw [evalTypedStmt]
    simp only [sub,eval]
  have ne : (src,i) ≠ (dst,i) := fun he => diff (congrArg Prod.fst he)
  obtain ⟨_,_,dl,dh,cl,ch,_⟩ := s.transfer v fromKey toKey ne lo hi
  obtain ⟨live,saved⟩ := h.save fresh q
  let localCtx := ctx.pushLocal name (.intV q)
  let mid := deposit ctx.lay m (src,i) (amount ctx.lay m (src,i) - q)
  have step1 := record_update (ctx:=localCtx) v fromKey live saved minus m rfl dl dh
    (pc+1) asp ack asc (.store bsp bck bsc dst lane .i32 credit :: rest)
  have stable := amount_else v fromKey toKey ne m (amount ctx.lay m (src,i) - q)
  have step2 := record_update (ctx:=localCtx) v toKey live saved plus mid
    (congrArg (· + q) stable) cl ch (pc+2) bsp bck bsc rest
  simp only [List.cons_append,List.nil_append]
  rw [run_cons]
  dsimp only [sub] at bound
  rw [bound]
  exact step1.trans step2

/-- Include extra (possibly signed) neighbors when checking for aliasing.
    Only the conserved accounts require the nonnegativity invariant. -/
theorem move_exact {ks : List Key} {src dst : Key} {lay : SoaLayout} {m : Mem}
    (v : Valid lay ks) (s : Safe lay ks m) (a : src ∈ ks) (b : dst ∈ ks)
    (diff : src ≠ dst) {q : Int} (lo : 0 ≤ q) (hi : q ≤ amount lay m src) :
    let out := move lay m src dst q
    Safe lay ks out ∧ total lay out ks = total lay m ks ∧
    amount lay out src = amount lay m src - q ∧
    amount lay out dst = amount lay m dst + q :=
  (s.transfer v a b diff lo hi).2.2.2.2.2.2

end WrelaVerify.Ledger
