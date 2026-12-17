/- Certify a sole owner writer for a plain motor word. This proves custody,
   not physical validity of a sensor producer or authority to actuate. -/
import WrelaVerify.PrivateHistory
import WrelaVerify.FloorPayment

namespace WrelaVerify.ActuatorEgress
open WrelaCore WrelaLang Projection

private def writesField (field : String) : TypedDynStmt → Bool
  | .store _ _ _ name _ _ _ => name == field
  | .shear _ _ _ (.fieldT name _) _ _ _ => name == field
  | _ => false

private def initializedAt (p : TypedDeclProg) (field : String) (value : Nat) : Bool :=
  p.raw.items.any fun item => match item with
    | .fieldDecl spec => spec.name == field && spec.initVal == value && spec.initHex.isNone
    | _ => false

private def soleWriter (p : TypedDeclProg) (field : String) : Bool :=
  match p.dynamics[policySlot p]? with
  | some ⟨_,_,_,_,.agent owner,[.forEach _ _ (.agent loopOwner) i dom body],_⟩ =>
    let fieldMatches := (p.env.findField field).any fun f =>
      f.blanket == .actuator && f.ty == .i32 && f.dom == dom
    let ownWrite := match body.filter (writesField field) with
      | [.store _ _ (.agent writer) _ index .i32 _] =>
        owner == loopOwner && owner == writer && owner == i && owner == index
      | _ => false
    fieldMatches && ownWrite
  | _ => false

/-- Check a structural single-write convention inside the already-certified
    owner kernel, with a neutral initial word. Other effects are ruled out by S4. -/
def soleStore (p : TypedDeclProg) (field : String) : Bool :=
  initializedAt p field 0 && soleWriter p field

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

/-- The row is straight-line and has exactly one store to this word,
    at the loop's own index. A missing store cannot use the initializer. -/
def OwnStore (d : TypedDynamicsDecl) (field : String) : Prop :=
  ∃ lane dom sp clk ops wr wc rhs,
    d.scope = .agent lane ∧ d.body = [.forEach sp clk (.agent lane) lane dom ops] ∧
      ops.filter (writesField field) = [.store wr wc (.agent lane) field lane .i32 rhs]

private theorem soleWriter_sound (p : TypedDeclProg) (field : String) (d : TypedDynamicsDecl)
    (atSlot : p.dynamics[policySlot p]? = some d) (ok : soleWriter p field) :
    OwnStore d field := by
  unfold soleWriter at ok
  rw [atSlot] at ok
  split at ok <;> try contradiction
  rename_i name dclk loc rewind owner sp clk loopOwner lane dom body dsp hd
  obtain ⟨_, unique⟩ := Bool.and_eq_true_iff.mp ok
  split at unique <;> try contradiction
  rename_i wr wc writer target index rhs heq
  simp only [Bool.and_eq_true, beq_iff_eq] at unique
  obtain ⟨⟨⟨sLoop,sWriter⟩,sLane⟩,sIndex⟩ := unique
  subst loopOwner writer lane index
  have hw : .store wr wc (.agent owner) target owner .i32 rhs ∈ body.filter (writesField field) := by
    rw [heq]
    exact List.mem_cons_self
  have htarget : target = field := by
    have q := (List.mem_filter.mp hw).2
    simpa [writesField] using q
  subst target
  simp only [Option.some.injEq] at hd
  subst d
  exact ⟨owner,dom,sp,clk,body,wr,wc,rhs,rfl,rfl,heq⟩

/-- Join the existing native owner producer and the exact legacy paid floor
    in the same typed schedule. A paid command from the previous tick is not
    evidence that settlement consumed this dispatch's proposal.
    This checks source order only: not a committed cursor or physical veto. -/
def certifyPaidHandoff (p : TypedDeclProg) (lay : SoaLayout) : Bool :=
  let produced := match p.dynamics[policySlot p]? with
    | some ⟨_,_,_,_,.agent _,[.forEach _ _ (.agent _) _ "Agent" _],_⟩ => true
    | _ => false
  -- The force has no defaulting rule. Its current owner store executes
  -- before settlement; what the initializer says cannot replace that store.
  Floor.Billing.certify p lay && produced && ownerCount p lay == Floor.owners p &&
    soleStore p "Mind__command" && soleWriter p "Mind__force" &&
    policySlot p + 1 == Floor.slot p && certifyHistory p lay

open Floor.Billing in
/-- The actual checked policy dispatch produces the snapshot sampled by
    settlement. Its own force is also the force billed by the original
    account kernel. Exact legacy settlement and payment remain prerequisites,
    not interchangeable ways to pass this check. -/
theorem paid_handoff (p : TypedDeclProg) (lay : SoaLayout)
    (ok : certifyPaidHandoff p lay) (t i : Nat) (hi : i < Floor.owners p) :
    ∃ d tail, p.dynamics.drop (policySlot p) = d :: tail ∧
      OwnStore d "Mind__command" ∧ OwnStore d "Mind__force" ∧
      let m := evalDeclSteps p lay (initDeclMem p lay) t
      let next := evalDeclSteps p lay (initDeclMem p lay) (t+1)
      let produced := executeAt p lay d (atEntry p lay (policySlot p) m)
        (p.dynamics.take (policySlot p)).length
      atEntry p lay (Floor.slot p) m = produced ∧
      let action := reading lay next i "Body__action"
      let force := reading lay produced i "Mind__force"
      let start := books lay m i
      let finish := books lay next i
      action = Floor.result lay produced i ∧
      finish = start.post action force ∧
      (action ≠ 0 → 1 ≤ Floor.price action force ∧ Floor.price action force ≤ start.charge ∧
        finish.charge = start.charge - Floor.price action force ∧ finish.reserve = start.reserve ∧
        finish.heat + finish.acoustic = start.heat + start.acoustic + Floor.price action force) := by
  simp only [certifyPaidHandoff, Bool.and_eq_true, beq_iff_eq] at ok
  obtain ⟨⟨⟨⟨⟨⟨paid, _⟩, count⟩, command⟩, force⟩, order⟩, history⟩ := ok
  have hown : i < ownerCount p lay := count.symm ▸ hi
  have kernel := List.all_eq_true.mp (Bool.and_eq_true_iff.mp history).2 i (List.mem_range.mpr hown)
  unfold privateKernel privateKernelWith at kernel
  split at kernel <;> try contradiction
  rename_i d tail atPolicy
  obtain ⟨around, _⟩ := Bool.and_eq_true_iff.mp kernel
  have dAt : p.dynamics[policySlot p]? = some d := by
    have head := congrArg (fun xs : List TypedDynamicsDecl => xs[0]?) atPolicy
    change (p.dynamics.drop (policySlot p))[0]? = some d at head
    simpa only [List.getElem?_drop, Nat.add_zero] using head
  have cmdStore := soleWriter_sound p "Mind__command" d dAt (Bool.and_eq_true_iff.mp command).2
  have forceStore := soleWriter_sound p "Mind__force" d dAt force
  refine ⟨d, tail, atPolicy, cmdStore, forceStore, ?_⟩
  dsimp only
  have snapshot := next_entry _ _ _ _ _ _
    (evalDeclSteps p lay (initDeclMem p lay) t) atPolicy around
  rw [order] at snapshot
  refine ⟨snapshot, ?_, ?_, ?_⟩
  · rw [← snapshot]
    exact Floor.settled_action p lay (Bool.and_eq_true_iff.mp paid).1 t i hi
  · rw [← snapshot]
    exact statement p lay paid t i hi
  · rw [← snapshot]
    exact paid_action p lay paid t i hi

end WrelaVerify.ActuatorEgress
