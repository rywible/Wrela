/- Match complete ordered debit / credit groups in the elaborated
   program. A source field, index or amount change invalidates the group. -/
import WrelaVerify.LedgerExpr
import WrelaVerify.LocalLoop

namespace WrelaVerify.Ledger
open WrelaCore WrelaLang Projection

def update (add : Bool) (lane name ticket : String) : TypedExpr → Bool
  | .binop _ .i32 _ _ op a (.var _ .i32 _ _ x) =>
    decide (op = if add then .add else .sub) && x == ticket && access lane name a
  | _ => false

def changeBy (add : Bool) (x q : Int) := if add then x + q else x - q

theorem update_sound {ctx : EvalCtx} {lane name ticket : String} {i : Nat}
    {ks : List Key} {e : TypedExpr} {add : Bool} {q : Int}
    (v : Valid ctx.lay ks) (mem : (name,i) ∈ ks)
    (h : Here ctx lane i) (bound : ctx.findLocal ticket = some (.intV q))
    (ok : update add lane name ticket e = true) (m : Mem) (fuel : Nat) :
    evalTypedExpr (fuel+3) ctx m e =
      (.intV (maskDeclInt .i32 (changeBy add (amount ctx.lay m (name,i)) q)),m) := by
  unfold update at ok
  split at ok <;> try contradiction
  simp only [Bool.and_eq_true,decide_eq_true_eq,beq_iff_eq] at ok
  obtain ⟨⟨rfl,rfl⟩,read⟩ := ok
  have x := access_read (ctx:=ctx.childHold "l") v mem (h.child "l") read fuel m
  rw [evalTypedExpr]
  simp only [x]
  simp only [EvalCtx.findLocal] at bound
  simp only [evalTypedExpr,EvalCtx.childHold,EvalCtx.findLocal,bound]
  cases add <;> rfl

def atPC (ctx : EvalCtx) (pc : Nat) : EvalCtx := ctx.childHold ("s" ++ toString pc)

theorem run_cons (fuel : Nat) (ctx : EvalCtx) (m : Mem) (pc : Nat)
    (s : TypedDynStmt) (body : List TypedDynStmt) :
    runBody fuel ctx m pc (s :: body) =
      let r := evalTypedStmt fuel (atPC ctx pc) m s
      runBody fuel {r.1 with holdPath := ctx.holdPath} r.2 (pc+1) body := rfl

theorem record_update {ctx : EvalCtx} {lane name ticket : String} {i : Nat}
    {ks : List Key} {e : TypedExpr} {add : Bool} {q n : Int}
    (v : Valid ctx.lay ks) (mem : (name,i) ∈ ks)
    (h : Here ctx lane i) (bound : ctx.findLocal ticket = some (.intV q))
    (ok : update add lane name ticket e = true) (m : Mem)
    (eq : changeBy add (amount ctx.lay m (name,i)) q = n)
    (lo : 0 ≤ n) (hi : n ≤ ceiling) (pc : Nat) (sp : Span) (ck : ClockId)
    (sc : BlanketScope) (rest : List TypedDynStmt) :
    runBody 1023 ctx m pc (.store sp ck sc name lane .i32 e :: rest) =
      runBody 1023 ctx (deposit ctx.lay m (name,i) n) (pc+1) rest := by
  let sub := atPC ctx pc
  have src := update_sound (ctx := sub.childHold "rhs") v mem
    ((h.child _).child _) bound ok m 1019
  change evalTypedExpr 1022 (sub.childHold "rhs") m e =
    (.intV (maskDeclInt .i32 (changeBy add (amount ctx.lay m (name,i)) q)),m) at src
  rw [eq,mask_id lo hi] at src
  have dst : sub.findLocal lane = some (.intV i) := h.owner
  have result : evalTypedStmt 1023 sub m (.store sp ck sc name lane .i32 e) =
      (sub,deposit ctx.lay m (name,i) n) := by
    rw [evalTypedStmt]
    simp only [src,dst,Option.getD_some,DeclVal.asInt,Int.natAbs_natCast]
    exact Prod.ext rfl (write_field v mem m ctx.types n)
  rw [run_cons]
  dsimp only [sub] at result
  simp only [result]
  rfl

def checkPass (ks : List Key) (lane : String) (i : Nat) : List TypedDynStmt → Bool
  | [] => true
  | .letS _ _ _ ticket e :: .store _ _ _ src u .i32 a :: .store _ _ _ dst w .i32 b :: rest =>
    decide (ticket ≠ lane ∧ u = lane ∧ w = lane ∧ (src,i) ∈ ks ∧ (dst,i) ∈ ks ∧ src ≠ dst) &&
    request lane src e && update false lane src ticket a && update true lane dst ticket b &&
    checkPass ks lane i rest
  | _ => false

theorem record_request {ctx : EvalCtx} {lane name : String} {i : Nat} {ks : List Key}
    (v : Valid ctx.lay ks) (mem : (name,i) ∈ ks) (h : Here ctx lane i)
    (e : TypedExpr) (ok : request lane name e = true) (m : Mem) (s : Safe ctx.lay ks m)
    (ticket : String) (pc : Nat) (sp : Span) (ck : ClockId) (sc : BlanketScope)
    (rest : List TypedDynStmt) :
    ∃ q, 0 ≤ q ∧ q ≤ amount ctx.lay m (name,i) ∧
      runBody 1023 ctx m pc (.letS sp ck sc ticket e :: rest) =
        runBody 1023 (ctx.pushLocal ticket (.intV q)) m (pc+1) rest := by
  let sub := atPC ctx pc
  obtain ⟨q,src,lo,hi⟩ := request_sound (ctx := sub.childHold "rhs") v mem s
    ((h.child _).child _) ok 1019
  refine ⟨q,lo,hi,?_⟩
  have result : evalTypedStmt 1023 sub m (.letS sp ck sc ticket e) =
      (sub.pushLocal ticket (.intV q),m) := by
    rw [evalTypedStmt]
    simp only [src]
  rw [run_cons]
  dsimp only [sub] at result
  simp only [result]
  rfl

theorem pass_sound (ks : List Key) (lane : String) (i : Nat) (body : List TypedDynStmt)
    (ok : checkPass ks lane i body = true) (ctx : EvalCtx) (pc : Nat)
    (h : Here ctx lane i) (v : Valid ctx.lay ks) (m : Mem) (s : Safe ctx.lay ks m) :
    let done := runBody 1023 ctx m pc body
    Safe ctx.lay ks done ∧ total ctx.lay done ks = total ctx.lay m ks := by
  fun_induction checkPass ks lane i body generalizing ctx pc m
  case case1 => exact ⟨s,rfl⟩
  case case2 sp ck sc ticket e asp ack asc src u a bsp bck bsc dst w b rest ih =>
    simp only [Bool.and_eq_true,decide_eq_true_eq] at ok
    obtain ⟨⟨⟨⟨⟨fresh,eu,ew,fromKey,toKey,diff⟩,req⟩,minus⟩,plus⟩,next⟩ := ok
    subst u w
    obtain ⟨q,lo,hi,record⟩ := record_request v fromKey h e req m s ticket pc sp ck sc
      (.store asp ack asc src lane .i32 a :: .store bsp bck bsc dst lane .i32 b :: rest)
    have ne : (src,i) ≠ (dst,i) := fun he => diff (congrArg Prod.fst he)
    obtain ⟨_,_,dl,dh,cl,ch,safe,conserved,_,_⟩ := s.transfer v fromKey toKey ne lo hi
    obtain ⟨live,saved⟩ := h.save fresh q
    let here := ctx.pushLocal ticket (.intV q)
    let mid := deposit ctx.lay m (src,i) (amount ctx.lay m (src,i) - q)
    let done := deposit ctx.lay mid (dst,i) (amount ctx.lay m (dst,i) + q)
    have debit := record_update (ctx:=here) v fromKey live saved minus m rfl dl dh
      (pc+1) asp ack asc (.store bsp bck bsc dst lane .i32 b :: rest)
    have same := amount_else v fromKey toKey ne m (amount ctx.lay m (src,i) - q)
    have credit := record_update (ctx:=here) v toKey live saved plus mid
      (congrArg (· + q) same) cl ch (pc+2) bsp bck bsc rest
    have finish := ih next here (pc+3) live v done safe
    dsimp only
    rw [record,debit]
    erw [credit]
    exact ⟨finish.1,finish.2.trans conserved⟩
  case case3 => contradiction

end WrelaVerify.Ledger
