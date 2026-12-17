/- S4, private transition implication. Packet equality is a premise
   at the actual sampling boundary. This makes no assumption about
   peer state, body schemas, other agents' packets or world equality. -/
import WrelaVerify.History
import WrelaVerify.PrivateLoop
import WrelaVerify.ScheduleCut

namespace WrelaVerify.Projection
open WrelaLang WrelaCore FieldEffects

def privateKernelWith (p : TypedDeclProg) (lay : SoaLayout) (k owner : Nat)
    (cover : String → Bool) : Bool :=
  match p.dynamics.drop k with
  | d :: tail =>
    surrounded (owned p lay owner) p lay k d tail &&
      match d.scope,d.body with
      | .agent _,[s] => checkPrivateLoopWith p lay owner cover s
      | _,_ => false
  | _ => false

def privateKernel (p : TypedDeclProg) (lay : SoaLayout) (k owner : Nat) : Bool :=
  privateKernelWith p lay k owner (coveredFields p lay)

theorem single_body (fuel : Nat) (ctx : EvalCtx) (m : Mem) (i : Nat) (s : TypedDynStmt) :
    runBody fuel ctx m i [s] = (evalTypedStmt fuel (ctx.childHold ("s" ++ toString i)) m s).2 := rfl

theorem private_step_with (p : TypedDeclProg) (lay : SoaLayout) (k owner : Nat)
    (cover : String → Bool) (ok : privateKernelWith p lay k owner cover = true) (a b : Mem)
    (init : Agrees (owned p lay owner) a b)
    (input : Agrees (packets p lay owner) (atEntry p lay k a) (atEntry p lay k b)) :
    Agrees (owned p lay owner) (evalDeclStep p lay a).1 (evalDeclStep p lay b).1 := by
  unfold privateKernelWith at ok
  split at ok <;> try contradiction
  rename_i d tail sched
  obtain ⟨frames,body⟩ := Bool.and_eq_true_iff.mp ok
  obtain ⟨previous,post⟩ := surround_sound _ _ _ _ _ _ a sched frames
  obtain ⟨previous',post'⟩ := surround_sound _ _ _ _ _ _ b sched frames
  have same : Agrees (personal p lay owner) (atEntry p lay k a) (atEntry p lay k b) :=
    (previous.trans (init.trans previous'.symm)).join input
  apply post.trans
  apply Agrees.trans _ post'.symm
  split at body <;> try contradiction
  rename_i _ s _ ops
  let ctx := root p lay (atEntry p lay k a)
    ("dyn:" ++ d.name ++ "#" ++ toString (p.dynamics.take k).length)
  have each := privateLoopWith_sound owner (ctx.childHold ("s" ++ toString 0)) (atEntry p lay k b)
    (atEntry p lay k a) (atEntry p lay k b) cover s rfl body same
  simp only [executeAt,ops,single_body]
  exact each.left

theorem private_step (p : TypedDeclProg) (lay : SoaLayout) (k owner : Nat)
    (ok : privateKernel p lay k owner = true) (a b : Mem)
    (init : Agrees (owned p lay owner) a b)
    (input : Agrees (packets p lay owner) (atEntry p lay k a) (atEntry p lay k b)) :
    Agrees (owned p lay owner) (evalDeclStep p lay a).1 (evalDeclStep p lay b).1 :=
  private_step_with p lay k owner _ ok a b init input

def sameDeliveries (p : TypedDeclProg) (lay : SoaLayout) (k owner : Nat) (a b : Mem)
    (n : Nat) : Prop :=
  ∀ t < n, Agrees (packets p lay owner)
    (atEntry p lay k (evalDeclSteps p lay a t))
    (atEntry p lay k (evalDeclSteps p lay b t))

/-- Equality of every committed private byte and intent at every
    prefix of two source executions with matching deliveries. -/
theorem private_history_with (p : TypedDeclProg) (lay : SoaLayout) (k owner : Nat)
    (cover : String → Bool) (ok : privateKernelWith p lay k owner cover = true) (a b : Mem)
    (init : Agrees (owned p lay owner) a b) (n : Nat)
    (inputs : sameDeliveries p lay k owner a b n) :
    ∀ t ≤ n, Agrees (owned p lay owner) (evalDeclSteps p lay a t) (evalDeclSteps p lay b t) := by
  apply History.prefixes (evalDeclSteps p lay a) (evalDeclSteps p lay b)
    (Agrees (owned p lay owner)) _ init _ n inputs
  intro t prior packet
  rw [last_step,last_step]
  exact private_step_with p lay k owner cover ok _ _ prior packet

theorem private_history (p : TypedDeclProg) (lay : SoaLayout) (k owner : Nat)
    (ok : privateKernel p lay k owner = true) (a b : Mem)
    (init : Agrees (owned p lay owner) a b) (n : Nat)
    (inputs : sameDeliveries p lay k owner a b n) :
    ∀ t ≤ n, Agrees (owned p lay owner) (evalDeclSteps p lay a t) (evalDeclSteps p lay b t) :=
  private_history_with p lay k owner _ ok a b init n inputs

def policySlot (p : TypedDeclProg) : Nat :=
  p.dynamics.findIdx fun d => match d.scope with
    | .agent _ => true
    | _ => false

def ownerCount (p : TypedDeclProg) (lay : SoaLayout) : Nat :=
  match p.dynamics.drop (policySlot p) with
  | d :: _ => match d.body with
    | [.forEach _ _ _ _ dom _] => extent p lay dom
    | _ => 0
  | _ => 0

def certifyHistory (p : TypedDeclProg) (lay : SoaLayout) : Bool :=
  let n := ownerCount p lay
  n > 0 && (List.range n).all (privateKernel p lay (policySlot p))

theorem certifyHistory_sound (p : TypedDeclProg) (lay : SoaLayout)
    (ok : certifyHistory p lay = true) (owner : Nat) (valid : owner < ownerCount p lay)
    (a b : Mem) (init : Agrees (owned p lay owner) a b) (n : Nat)
    (inputs : sameDeliveries p lay (policySlot p) owner a b n) :
    ∀ t ≤ n, Agrees (owned p lay owner) (evalDeclSteps p lay a t) (evalDeclSteps p lay b t) :=
  private_history p lay (policySlot p) owner
    (List.all_eq_true.mp (Bool.and_eq_true_iff.mp ok).2 owner (List.mem_range.mpr valid))
    a b init n inputs

/-- Separate admission for a mind that declares no actuators. Every
    protected field and packet still satisfies the original layout checks. -/
private def coveredMindFields (p : TypedDeclProg) (lay : SoaLayout) (dom : String) : Bool :=
  !(p.env.fields.any (·.blanket == .actuator)) &&
  p.env.fields.any (fun f => f.blanket == .mind && f.ty == .i32) &&
  p.env.fields.any (fun f => packetField f && f.ty == .i32) && coveredLayout p lay dom

/-- A nonconstant recurrence demonstrated by the actual typed owner
    policy. Packets and prior private state are independent controls.
    The values are not receipts and the controls do not assert physical
    reachability of arbitrary packets. -/
structure LocalRecurrence (p : TypedDeclProg) (lay : SoaLayout)
    (k owner : Nat) (policy : TypedDynamicsDecl) where
  cell : ByteSpan
  ownedCell : cell ∈ owned p lay owner
  sample : Mem
  changedPrior : Mem
  changedPacket : Mem
  samePackets : Agrees (packets p lay owner) sample changedPrior
  samePrior : Agrees (owned p lay owner) sample changedPacket
  differentPrior : equalOn (owned p lay owner) sample changedPrior = false
  differentPacket : equalOn (packets p lay owner) sample changedPacket = false
  updated : (executeAt p lay policy sample k).readSpan cell ≠ sample.readSpan cell
  dependsOnPrior : (executeAt p lay policy sample k).readSpan cell ≠
    (executeAt p lay policy changedPrior k).readSpan cell
  dependsOnPacket : (executeAt p lay policy sample k).readSpan cell ≠
    (executeAt p lay policy changedPacket k).readSpan cell

private def toggleLowBit (m : Mem) (sp : ByteSpan) : Mem :=
  let low := {sp with len := 1}
  match m.readSpan low with
  | some [b] => (m.writeSpan low [b ^^^ 1]).getD m
  | _ => m

/-- At most three policy evaluations per owner. Use an initialized local packet
    bundle and its fixed low-bit toggle, then toggle only actually changed
    prior private words. Select a discriminating output by byte comparison,
    not repeated executions per field. -/
private def localRecurrence (p : TypedDeclProg) (lay : SoaLayout)
    (k owner : Nat) (policy : TypedDynamicsDecl) : Option (LocalRecurrence p lay k owner policy) := do
  let init := initDeclMem p lay
  let sensors := fieldView p lay (fun f => packetField f && f.ty == .i32) owner
  let words := fieldView p lay (fun f => f.blanket == .mind && f.ty == .i32) owner
  let sample := sensors.foldl toggleLowBit init
  let next := executeAt p lay policy sample k
  let updated := words.filter (fun c => next.readSpan c != sample.readSpan c)
  let changedPrior := updated.foldl toggleLowBit sample
  if controls : equalOn (packets p lay owner) sample changedPrior = true ∧
      equalOn (owned p lay owner) sample init = true ∧
      equalOn (owned p lay owner) sample changedPrior = false ∧
      equalOn (packets p lay owner) sample init = false then
    let withOtherMemory := executeAt p lay policy changedPrior k
    let withOtherPacket := executeAt p lay policy init k
    updated.findSome? fun cell =>
      if good : cell ∈ owned p lay owner ∧ next.readSpan cell ≠ sample.readSpan cell ∧
          next.readSpan cell ≠ withOtherMemory.readSpan cell ∧ next.readSpan cell ≠ withOtherPacket.readSpan cell then
        some ⟨cell,good.1,sample,changedPrior,init,(equalOn_iff _ _ _).mp controls.1,
          (equalOn_iff _ _ _).mp controls.2.1,controls.2.2.1,controls.2.2.2,
          good.2.1,good.2.2.1,good.2.2.2⟩
      else none
  else none

/-- The actuator-bearing check is not a fallback. This new route has
    explicit bounds before any source-local witness execution. -/
def certifyMindHistory (p : TypedDeclProg) (lay : SoaLayout) : Bool :=
  let k := policySlot p
  let n := ownerCount p lay
  match p.dynamics[k]? with
  | some d => n > 0 && n ≤ 8 && lay.memLayout.totalBytes ≤ 4*1024*1024 &&
    (p.env.fields.filter fun f => privateField f || packetField f).length ≤ 96 &&
    (List.range n).all (fun owner =>
      privateKernelWith p lay k owner (coveredMindFields p lay) &&
      (localRecurrence p lay k owner d).isSome)
  | none => false

/-- An actuatorless success proves the same conditional private-state
    history and a separately discriminating local recurrence for the real
    certified policy. It grants no physical actuation or packet provenance. -/
theorem certifyMindHistory_sound (p : TypedDeclProg) (lay : SoaLayout)
    (ok : certifyMindHistory p lay = true) (owner : Nat) (valid : owner < ownerCount p lay)
    (a b : Mem) (init : Agrees (owned p lay owner) a b) (n : Nat)
    (inputs : sameDeliveries p lay (policySlot p) owner a b n) :
    (∃ d, p.dynamics[policySlot p]? = some d ∧ Nonempty (LocalRecurrence p lay (policySlot p) owner d)) ∧
    ∀ t ≤ n, Agrees (owned p lay owner) (evalDeclSteps p lay a t) (evalDeclSteps p lay b t) := by
  unfold certifyMindHistory at ok
  dsimp only at ok
  cases policy : p.dynamics[policySlot p]? with
  | none => simp [policy] at ok
  | some d =>
    rw [policy] at ok
    have allOwners := (Bool.and_eq_true_iff.mp ok).2
    have localOk := List.all_eq_true.mp allOwners owner (List.mem_range.mpr valid)
    obtain ⟨admitted,witness⟩ := Bool.and_eq_true_iff.mp localOk
    obtain ⟨actual,_⟩ := Option.isSome_iff_exists.mp witness
    exact ⟨⟨d,rfl,⟨actual⟩⟩,
      private_history_with p lay (policySlot p) owner (coveredMindFields p lay) admitted a b init n inputs⟩

end WrelaVerify.Projection
