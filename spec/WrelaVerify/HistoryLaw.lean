/- The diagnostic worker and a transactional observer can sample the
   same laws while taking different actions on failure. The incoming
   memory includes the actual input segment for this tick. -/
import WrelaVerify.ReductionRows
import WrelaVerify.History

namespace WrelaVerify.History
open WrelaCore WrelaLang

variable (p : TypedDeclProg) (lay : SoaLayout)

@[inline] def sampleLaw (types : List TypeDecl) (before : Mem) (tick : Nat)
    (after : Mem) (item : TypedLawDecl × Nat) : Option Bool :=
  if clockFiresAt p.env types lay before tick item.1.clk then
    some (evalLawAt p lay types after item.1 item.2)
  else none

def lawView (pair : Mem × Mem) :=
  let types := p.raw.items.filterMap fun | .typeDecl d => some d | _ => none
  let tick := ((tickLens.read pair.1).map BitVec.toNat).getD 0
  (p.laws.map fun law => clockFiresAt p.env types lay pair.1 tick law.clk,
    evalLaws p lay pair.2)

def samples (pair : Mem × Mem) :=
  let types := p.raw.items.filterMap fun | .typeDecl d => some d | _ => none
  let tick := ((tickLens.read pair.1).map BitVec.toNat).getD 0
  p.laws.zipIdx.map (sampleLaw p lay types pair.1 tick pair.2)

def selectSamples (v : List Bool × List (String × Bool)) :=
  List.zipWith (fun enabled row => if enabled then some row.2 else none) v.1 v.2

theorem select_exact (pair : Mem × Mem) :
    selectSamples (lawView p lay pair) = samples p lay pair := by
  simp only [selectSamples,lawView,evalLaws,samples]
  conv => lhs; arg 2; arg 2; rw [← List.zipIdx_map_fst 0 p.laws]
  rw [List.map_map,List.zipWith_map,List.zipWith_self]
  rfl

theorem law_sufficient : Sufficient (lawView p lay) (samples p lay) := by
  intro a b eq
  rw [← select_exact,← select_exact,eq]

/-- The worker's endpoint cache is sufficient when paired with the
    actual entering clock mask. It cannot replace that mask. -/
theorem cached_samples (before after : Mem) (old : Option (ReductionRows.Memo p (some lay))) :
    selectSamples ((lawView p lay (before,after)).1,
      (ReductionRows.endpoint p lay rfl old after).answers) =
    samples p lay (before,after) := by
  rw [ReductionRows.endpoint_exact]
  exact select_exact p lay _

end WrelaVerify.History
