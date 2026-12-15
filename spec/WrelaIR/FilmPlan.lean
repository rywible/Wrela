/- Hoist expression specialization outside a whole immutable chart.
   The plan stores source operations only. An unsupported expression
   goes through the original interpreter with its normal fuel limit. -/
import WrelaLang.ScalarPlan
import WrelaIR.OpticalKernel

namespace WrelaIR
open WrelaCore WrelaLang

structure FilmPlan where
  read : Nat → Nat → Nat
  specialized : Bool

@[noinline] def prepareFilm (prog : TypedDeclProg) (layout : SoaLayout) (m : Mem)
    (st : TypedStepDecl) (pose : Pga16Motor) (w h : Nat) : FilmPlan :=
  let types := prog.raw.items.filterMap fun | .typeDecl d => some d | _ => none
  let frame : Mem := {state := m.state, input := .empty, output := .empty,
                       table := .empty, evalSeg := .empty, scratch := .empty}
  let names := st.params.map Prod.fst
  let anchors := List.replicate (st.params.length - 11) (DeclVal.intV 0)
  let code := ScalarPlan.prepare ⟨prog,types,layout⟩ 512 st.body
  ⟨fun x y =>
    let args := (filmArgs pose w h x y).map DeclVal.intV ++ anchors
    ((code.run (names.zip args) frame).asInt % 16777216).toNat,
   code.specialized⟩

theorem prepareFilm_exact (prog : TypedDeclProg) (layout : SoaLayout) (m : Mem)
    (st : TypedStepDecl) (pose : Pga16Motor) (w h : Nat) :
    (prepareFilm prog layout m st pose w h).read = filmWord prog layout m st pose w h := by
  funext x y
  simp only [prepareFilm, ScalarPlan.prepare_exact]
  rfl

end WrelaIR
