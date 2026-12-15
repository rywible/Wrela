/- S4, private transition implication. Packet equality is a premise
   at the actual sampling boundary. This makes no assumption about
   peer state, body schemas, other agents' packets or world equality. -/
import WrelaVerify.History
import WrelaVerify.PrivateLoop
import WrelaVerify.ScheduleCut

namespace WrelaVerify.Projection
open WrelaLang WrelaCore FieldEffects

def privateKernel (p : TypedDeclProg) (lay : SoaLayout) (k owner : Nat) : Bool :=
  match p.dynamics.drop k with
  | d :: tail =>
    surrounded (owned p lay owner) p lay k d tail &&
      match d.scope,d.body with
      | .agent _,[s] => checkPrivateLoop p lay owner s
      | _,_ => false
  | _ => false

theorem single_body (fuel : Nat) (ctx : EvalCtx) (m : Mem) (i : Nat) (s : TypedDynStmt) :
    runBody fuel ctx m i [s] = (evalTypedStmt fuel (ctx.childHold ("s" ++ toString i)) m s).2 := rfl

theorem private_step (p : TypedDeclProg) (lay : SoaLayout) (k owner : Nat)
    (ok : privateKernel p lay k owner = true) (a b : Mem)
    (init : Agrees (owned p lay owner) a b)
    (input : Agrees (packets p lay owner) (atEntry p lay k a) (atEntry p lay k b)) :
    Agrees (owned p lay owner) (evalDeclStep p lay a).1 (evalDeclStep p lay b).1 := by
  unfold privateKernel at ok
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
  have each := privateLoop_sound owner (ctx.childHold ("s" ++ toString 0)) (atEntry p lay k b)
    (atEntry p lay k a) (atEntry p lay k b) s rfl body same
  simp only [executeAt,ops,single_body]
  exact each.left

def sameDeliveries (p : TypedDeclProg) (lay : SoaLayout) (k owner : Nat) (a b : Mem)
    (n : Nat) : Prop :=
  ∀ t < n, Agrees (packets p lay owner)
    (atEntry p lay k (evalDeclSteps p lay a t))
    (atEntry p lay k (evalDeclSteps p lay b t))

/-- Equality of every committed private byte and intent at every
    prefix of two source executions with matching deliveries. -/
theorem private_history (p : TypedDeclProg) (lay : SoaLayout) (k owner : Nat)
    (ok : privateKernel p lay k owner = true) (a b : Mem)
    (init : Agrees (owned p lay owner) a b) (n : Nat)
    (inputs : sameDeliveries p lay k owner a b n) :
    ∀ t ≤ n, Agrees (owned p lay owner) (evalDeclSteps p lay a t) (evalDeclSteps p lay b t) := by
  apply History.prefixes (evalDeclSteps p lay a) (evalDeclSteps p lay b)
    (Agrees (owned p lay owner)) _ init _ n inputs
  intro t prior packet
  rw [last_step,last_step]
  exact private_step p lay k owner ok _ _ prior packet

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

end WrelaVerify.Projection
