/- Certify a sole owner writer for a plain motor word. This proves custody,
   not physical validity of a sensor producer or authority to actuate. -/
import WrelaVerify.PrivateHistory

namespace WrelaVerify.ActuatorEgress
open WrelaCore WrelaLang Projection

private def writesField (field : String) : TypedDynStmt → Bool
  | .store _ _ _ name _ _ _ => name == field
  | .shear _ _ _ (.fieldT name _) _ _ _ => name == field
  | _ => false

private def initializedNeutral (p : TypedDeclProg) (field : String) : Bool :=
  p.raw.items.any fun item => match item with
    | .fieldDecl spec => spec.name == field && spec.initVal == 0 && spec.initHex.isNone
    | _ => false

/-- Check a structural single-write convention inside the already-certified
    owner kernel. Other statement types with effects are ruled out by S4. -/
def soleStore (p : TypedDeclProg) (field : String) : Bool :=
  match p.dynamics[policySlot p]? with
  | some ⟨_,_,_,_,.agent owner,[.forEach _ _ (.agent loopOwner) i dom body],_⟩ =>
    let fieldMatches := (p.env.findField field).any fun f =>
      f.blanket == .actuator && f.ty == .i32 && f.dom == dom
    let ownWrite := match body.filter (writesField field) with
      | [.store _ _ (.agent writer) _ index .i32 _] =>
        owner == loopOwner && owner == writer && owner == i && owner == index
      | _ => false
    fieldMatches && initializedNeutral p field && ownWrite
  | _ => false

def listed (p : TypedDeclProg) (lay : SoaLayout) : List String :=
  if certifyHistory p lay then
    p.env.fields.filterMap fun f => if soleStore p f.name then some f.name else none
  else []

def fieldView (p : TypedDeclProg) (lay : SoaLayout) (field : String) (owner : Nat) : View :=
  Projection.fieldView p lay (fun f => f.blanket == .actuator && f.name == field) owner

/-- A consumer of this field can depend on the owner's delivered packets and
    private initial state, not on a raw host payload while those stay equal.
    Neither the value nor the contents of the packets are exported by the
    custody checker. Physical admissibility is a separate obligation. -/
theorem custody_history (p : TypedDeclProg) (lay : SoaLayout) (field : String) (owner : Nat)
    (checked : field ∈ listed p lay) (valid : owner < ownerCount p lay)
    (a b : Mem) (init : Agrees (owned p lay owner) a b) (n : Nat)
    (inputs : sameDeliveries p lay (policySlot p) owner a b n) :
    soleStore p field = true ∧
    ∀ t ≤ n, Agrees (fieldView p lay field owner) (evalDeclSteps p lay a t) (evalDeclSteps p lay b t) := by
  obtain ⟨ok,shape⟩ : certifyHistory p lay = true ∧ soleStore p field = true := by
    unfold listed at checked
    split at checked
    · rename_i isolation
      obtain ⟨f,_,hit⟩ := List.mem_filterMap.mp checked
      split at hit
      · rename_i good
        exact ⟨isolation, Option.some.inj hit ▸ good⟩
      · contradiction
    · simp at checked
  have history := certifyHistory_sound p lay ok owner valid a b init n inputs
  refine ⟨shape, ?_⟩
  intro t ht
  have h := history t ht
  refine ⟨h.size, fun span main => h.get span ?_⟩
  unfold fieldView Projection.fieldView at main
  unfold owned Projection.fieldView
  obtain ⟨f,found,hit⟩ := List.mem_filterMap.mp main
  refine List.mem_filterMap.mpr ⟨f,found,?_⟩
  split at hit
  · rename_i matched
    have act := ((Bool.and_eq_true _ _).mp matched).1
    simpa only [privateField,act,Bool.or_true,ite_true] using hit
  · contradiction

end WrelaVerify.ActuatorEgress
