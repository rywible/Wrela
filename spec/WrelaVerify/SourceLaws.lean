/- Complete disjunction used by the source-law endpoint. -/
import WrelaVerify.SourceSheaf
import WrelaVerify.SourceLedger

namespace WrelaVerify
open WrelaLang

def certifyLaw (p : TypedDeclProg) (lay : SoaLayout) (lw : TypedLawDecl) : Bool :=
  certifySum p lay lw || Projection.certifySheaf p lay lw.name || Ledger.certify p lay lw.name

theorem certifyLaw_observed (p : TypedDeclProg) (lay : SoaLayout) (lw : TypedLawDecl)
    (h : certifyLaw p lay lw = true) (t : Nat) :
    (lw.name,true) ∈ evalLaws p lay (evalDeclSteps p lay (initDeclMem p lay) t) := by
  obtain next | ledger := Bool.or_eq_true_iff.mp h
  case inr => exact Ledger.observed _ _ _ ledger t
  rcases Bool.or_eq_true_iff.mp next with sum | cohort
  · exact certifySum_observed _ _ _ sum t
  · exact Projection.certifySheaf_observed _ _ _ _ cohort t

end WrelaVerify
