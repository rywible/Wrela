/- Forward a single-use edge amount through a local. Its expression
   still runs at the original clock, memory, path, and fuel. The binding
   may not shadow either endpoint, and the local must be the whole RHS. -/
import WrelaVerify.ConductionPass

namespace WrelaVerify.Conduction
open WrelaCore WrelaLang Ledger Projection

def forward (ops : List TypedDynStmt) : List TypedDynStmt :=
  match ops with
  | [.letS _ _ _ t e, .flux sp ck sc name u v dom ty (.var _ _ _ _ x)] =>
    if t == x && t != u && t != v then [.flux sp ck sc name u v dom ty e] else ops
  | _ => ops

theorem forward_exact (ops : List TypedDynStmt) (ctx : EvalCtx) (m : Mem) (f pc : Nat) :
    runBody (f+2) ctx m pc ops = runBody (f+2) ctx m pc (forward ops) := by
  unfold forward
  split
  case h_2 => rfl
  rename_i a b d t rhs sp ck sc name u v dom ty sa ta ca ba x
  split
  case isFalse => rfl
  rename_i guard
  simp only [Bool.and_eq_true,beq_iff_eq,bne_iff_ne] at guard
  obtain ⟨⟨rfl,hu⟩,hv⟩ := guard
  let r := evalTypedExpr (f+1) ((atPC ctx pc).childHold "rhs") m rhs
  let c := ctx.pushLocal t r.1
  have letEq : evalTypedStmt (f+2) (atPC ctx pc) m (.letS a b d t rhs) =
      ((atPC ctx pc).pushLocal t r.1,r.2) := rfl
  have varEq : evalTypedExpr (f+1) ((atPC c (pc+1)).childHold "rhs") r.2
      (.var sa ta ca ba t) = (r.1,r.2) := by
    rw [evalTypedExpr]
    simp only [c,atPC,EvalCtx.findLocal,EvalCtx.childHold,EvalCtx.pushLocal,
      List.find?_cons,beq_self_eq_true,Option.map_some]
  rw [run_cons]
  simp only [letEq]
  change (evalTypedStmt (f+2) (atPC c (pc+1)) r.2
    (.flux sp ck sc name u v dom ty (.var sa ta ca ba t))).2 =
    (evalTypedStmt (f+2) (atPC ctx pc) m (.flux sp ck sc name u v dom ty rhs)).2
  rw [evalTypedStmt,evalTypedStmt]
  simp only [varEq]
  have src : (atPC c (pc+1)).findLocal u = (atPC ctx pc).findLocal u := by
    simp [atPC,c,EvalCtx.findLocal,EvalCtx.pushLocal,EvalCtx.childHold,hu]
  have dst : (atPC c (pc+1)).findLocal v = (atPC ctx pc).findLocal v := by
    simp [atPC,c,EvalCtx.findLocal,EvalCtx.pushLocal,EvalCtx.childHold,hv]
  rw [src,dst]
  rfl

end WrelaVerify.Conduction
