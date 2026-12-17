import WrelaVerify.TwinBody

/- Two worlds may have different geometry, schedules and physical state.
   Require a matched private program and matching initial owner bytes.
   Equality of actual deliveries is a separate premise for every prefix. -/
namespace WrelaVerify.Twin
open WrelaLang WrelaCore Projection

def schedules (p q : TypedDeclProg) (k : Nat) : Bool :=
  decide ((p.dynamics.take k).length = (q.dynamics.take k).length) &&
    match p.dynamics.drop k,q.dynamics.drop k with
    | d::_,e::_ => kernel p q d e
    | _,_ => false

theorem transition (p q : TypedDeclProg) (lay : SoaLayout) (k i : Nat)
    (left : privateKernel p lay k i) (right : privateKernel q lay k i)
    (same : schedules p q k) (view : owned p lay i = owned q lay i)
    (a b : Mem) (state : Agrees (owned p lay i) a b)
    (delivered : Agrees (packets p lay i) (atEntry p lay k a) (atEntry q lay k b)) :
    Agrees (owned p lay i) (evalDeclStep p lay a).1 (evalDeclStep q lay b).1 := by
  simp only [schedules,Bool.and_eq_true,decide_eq_true_eq] at same
  obtain ⟨len,dyn⟩ := same
  split at dyn <;> try contradiction
  rename_i d _ e _ sched sched'
  simp only [privateKernel,privateKernelWith,sched,Bool.and_eq_true] at left
  simp only [privateKernel,privateKernelWith,sched',Bool.and_eq_true,← view] at right
  obtain ⟨prev,post⟩ := surround_sound _ _ _ _ _ _ a sched left.1
  obtain ⟨prev',post'⟩ := surround_sound _ _ _ _ _ _ b sched' right.1
  have together : Agrees (personal p lay i) (atEntry p lay k a) (atEntry q lay k b) :=
    (prev.trans (state.trans prev'.symm)).join delivered
  rw [← len,← kernel_sound lay _ _ dyn] at post'
  apply post.trans
  apply Agrees.trans _ post'.symm
  have body := left.2
  split at body <;> try contradiction
  rename_i _ s _ ops
  let ctx := root p lay (atEntry p lay k a)
    ("dyn:" ++ d.name ++ "#" ++ toString (p.dynamics.take k).length)
  have each := privateLoop_sound i (ctx.childHold ("s" ++ toString 0)) (atEntry q lay k b)
    (atEntry p lay k a) (atEntry q lay k b) s rfl body together
  simp only [executeAt,ops,single_body]
  exact each.left


def schema (p : TypedDeclProg) :=
  (p.env.fields.filter fun f => packetField f || privateField f).map fun f =>
    (f.name,f.dom,f.ty,f.blanket)

def certify (p q : TypedDeclProg) (l r : SoaLayout) : Bool :=
  decide (l = r ∧ policySlot p = policySlot q ∧ ownerCount p l = ownerCount q r ∧
    schema p = schema q) &&
    schedules p q (policySlot p) && certifyHistory p l && certifyHistory q r &&
    let a := initDeclMem p l
    let b := initDeclMem q r
    (List.range (ownerCount p l)).all fun i =>
      decide (owned p l i = owned q r i ∧ packets p l i = packets q r i) &&
        equalOn (owned p l i) a b

def stateAt (p : TypedDeclProg) (lay : SoaLayout) (t : Nat) :=
  evalDeclSteps p lay (initDeclMem p lay) t

def boundary (p : TypedDeclProg) (lay : SoaLayout) (t : Nat) :=
  atEntry p lay (policySlot p) (stateAt p lay t)

def Deliveries (p q : TypedDeclProg) (l r : SoaLayout) (i n : Nat) : Prop :=
  ∀ t < n, Agrees (packets p l i) (boundary p l t) (boundary q r t)

def Private (p q : TypedDeclProg) (l r : SoaLayout) (i n : Nat) : Prop :=
  ∀ t ≤ n, Agrees (owned p l i) (stateAt p l t) (stateAt q r t)

/-- Every matching delivery prefix forces the entire private history,
    including actions, to agree at each committed boundary. -/
theorem history (p q : TypedDeclProg) (l r : SoaLayout) (ok : certify p q l r)
    (i : Nat) (valid : i < ownerCount p l) (n : Nat) (inputs : Deliveries p q l r i n) :
    Private p q l r i n := by
  simp only [certify,Bool.and_eq_true,decide_eq_true_eq,List.all_eq_true,equalOn_iff] at ok
  obtain ⟨⟨⟨⟨⟨rfl,slot,count,_⟩,exec⟩,left⟩,right⟩,views⟩ := ok
  obtain ⟨⟨view,_⟩,init⟩ := views i (List.mem_range.mpr valid)
  have a := List.all_eq_true.mp (Bool.and_eq_true_iff.mp left).2 i (List.mem_range.mpr valid)
  have b := List.all_eq_true.mp (Bool.and_eq_true_iff.mp right).2 i
    (List.mem_range.mpr (count ▸ valid))
  rw [← slot] at b
  apply History.prefixes (stateAt p l) (stateAt q l) (Agrees (owned p l i))
    _ init _ n inputs
  intro t prior pkt
  unfold boundary at pkt
  rw [← slot] at pkt
  unfold stateAt
  rw [last_step,last_step]
  exact transition p q l _ i a b exec view _ _ prior pkt

end WrelaVerify.Twin
