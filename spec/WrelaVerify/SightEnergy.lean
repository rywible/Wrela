import WrelaVerify.SightCheck
import WrelaVerify.FloorPayment

/- Read the body ledger through the original world layout. The optical
   program replaces the scratch and display columns when it runs. -/
namespace WrelaVerify.Sight
open WrelaCore WrelaLang WrelaIR Floor.Billing

def physical (p : ParProg) :=
  Floor.Billing.certify p.prog p.layout &&
    (accounts (Floor.owners p.prog)).all fun k => (Ledger.location p.layout k).seg == .state

theorem preserved (p : ParProg) (checked : physical p) (a b : Mem) (eq : b.state = a.state)
    (i : Nat) (hi : i < Floor.owners p.prog) : books p.layout b i = books p.layout a i := by
  have schema := List.all_eq_true.mp (Bool.and_eq_true_iff.mp checked).2
  have read (k : Ledger.Key) (hk : k ∈ accounts (Floor.owners p.prog)) :
      Ledger.amount p.layout b k = Ledger.amount p.layout a k := by
    have seg := eq_of_beq (schema k hk)
    simp only [Ledger.amount,Mem.readSpan,seg,getSeg,eq]
  obtain ⟨c,r,h,s⟩ := money_keys hi
  unfold books reading
  rw [read _ c,read _ r,read _ h,read _ s]

/-- At any reachable boundary the exact read-only operator incurs
    zero additional ledger drift. It leaves each owner word unchanged.
    The preceding physical work has already been billed. -/
theorem energy (p : ParProg) (v : View) (checked : physical p) (valid : v.valid p)
    (sensor : Bool) (tick : Nat) :
    let init := initDeclMem p.prog p.layout
    let m := evalDeclSteps p.prog p.layout init tick
    ∃ out, Observation.execute (v.pipe p sensor) m (v.target sensor) v.cert =
        some (out,stateHash m) ∧
      ∀ i < Floor.owners p.prog, books p.layout out i = books p.layout m i ∧
        (books p.layout out i).total - (books p.layout init i).total = 0 := by
  intro init m
  have tier : checkScanoutCert (v.pipe p sensor) (v.target sensor) v.cert := by
    simp only [View.valid,Bool.and_eq_true] at valid
    cases sensor
    · exact valid.1.2
    · exact valid.2
  obtain ⟨out,run,eq,_⟩ := Optics.observe_exact _ m _ _ tier rfl
  refine ⟨out,run,fun i hi => ?_⟩
  have same := preserved p checked m out eq i hi
  have balance : (books p.layout m i).total = (books p.layout init i).total :=
    owner_closed _ _ (Bool.and_eq_true_iff.mp checked).1 tick i hi
  exact ⟨same,by rw [same,balance,Int.sub_self]⟩

end WrelaVerify.Sight
