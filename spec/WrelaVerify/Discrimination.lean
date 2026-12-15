/- Finite qualification. The consumer supplies the contract and the observation
   budget. An experiment supplies only named measurements and a proposed key. -/
import WrelaVerify.HistoryRun

namespace WrelaVerify.History.Discrimination
open WrelaCore

variable {X K Y : Type}

structure Adequate (view : X → K) (claim : X → Y) : Prop where
  decides : Sufficient view claim
  live : ∃ a b, claim a ≠ claim b

theorem contrast {view : X → K} {claim : X → Y} (ok : Adequate view claim) :
    ∃ a b, view a ≠ view b ∧ claim a ≠ claim b := by
  obtain ⟨a,b,h⟩ := ok.live
  exact ⟨a,b,fun eq => h (ok.decides a b eq),h⟩

/-- A finite separating suite extends to a larger domain only with coverage of
    both the observation and the independently specified effect. -/
theorem extend {A : Type} {view : A → K} {claim : A → Y}
    (ok : Adequate view claim) (obs : X → K) (effect : X → Y)
    (cover : ∀ x, ∃ a, obs x = view a ∧ effect x = claim a)
    (realize : ∀ a, ∃ x, effect x = claim a) : Adequate obs effect := by
  constructor
  · intro x y eq
    obtain ⟨a,ha,ea⟩ := cover x
    obtain ⟨b,hb,eb⟩ := cover y
    exact ea.trans ((ok.decides a b (ha.symm.trans (eq.trans hb))).trans eb.symm)
  · obtain ⟨a,b,h⟩ := ok.live
    obtain ⟨x,hx⟩ := realize a
    obtain ⟨y,hy⟩ := realize b
    exact ⟨x,y,fun eq => h (hx.symm.trans (eq.trans hy))⟩

/-- An active premise must occur in the newly committed suffix, even on resume. -/
def active {W D F R I : Type} (q : Request W D F R I) (fires : W → Bool) :=
  (q.finish.state.committedRev.take q.tape.length).any fires

theorem activated {W D F R I : Type} [DecidableEq W] [DecidableEq D]
    [DecidableEq F] [DecidableEq R] (q : Request W D F R I) (fires : W → Bool)
    (ok : check q && active q fires) :
    Segment q.policy q.transition q.start q.tape q.finish ∧ q.tape ≠ [] ∧
    ∃ w ∈ q.finish.state.committedRev.take q.tape.length, fires w = true := by
  obtain ⟨seg,hit⟩ := Bool.and_eq_true_iff.mp ok
  exact ⟨(check_iff q).mp seg,fun e => by simp [active,e] at hit,List.any_eq_true.mp hit⟩

abbrev Signals := List (List Int)

structure Reading where
  name : String
  signals : Signals
  deriving DecidableEq, Repr

structure Case where
  expected : Reading
  claim : String

structure Goal where
  cases : List Case
  ticks : Nat
  width : Nat
  available : List Nat

abbrev Member (g : Goal) := { a // a ∈ g.cases }

def observe (key : List Nat) (a : Case) : Signals :=
  key.map fun i => a.expected.signals[i]?.getD []

def agrees (key : List Nat) (a b : Case) :=
  decide (observe key a = observe key b ↔ a.claim = b.claim)

def separates (g : Goal) (key : List Nat) :=
  g.cases.all fun a => g.cases.all (agrees key a)

def Exact (g : Goal) (key : List Nat) : Prop :=
  ∀ a b : Member g, observe key a.val = observe key b.val ↔ a.val.claim = b.val.claim

theorem separates_iff (g : Goal) (key : List Nat) :
    separates g key = true ↔ Exact g key := by
  simp only [separates,List.all_eq_true,agrees,decide_eq_true_eq,Exact]
  exact ⟨fun h a b => h _ a.property _ b.property,fun h a ha b hb => h ⟨a,ha⟩ ⟨b,hb⟩⟩

def choices : List Nat → List (List Nat)
  | [] => [[]]
  | i :: is =>
    let rest := choices is
    rest ++ rest.map (i :: ·)

theorem complete {key allowed : List Nat} (sub : key.Sublist allowed) :
    key ∈ choices allowed := by
  induction sub with
  | slnil => simp [choices]
  | cons i _ ih => exact List.mem_append_left _ ih
  | cons_cons i _ ih => exact List.mem_append_right _ (List.mem_map_of_mem ih)

def wellFormed (g : Goal) :=
  decide (0 < g.ticks ∧ (g.cases.map (·.expected.name)).Nodup ∧
    g.available.Sublist (List.range g.width)) &&
  g.cases.all fun a =>
    decide (a.expected.name ≠ "" ∧ a.claim ≠ "" ∧ a.expected.signals.length = g.width) &&
    a.expected.signals.all (fun xs => decide (xs.length = g.ticks))

def live (g : Goal) :=
  g.cases.any fun a => g.cases.any fun b => decide (a.claim ≠ b.claim)

def minimal (g : Goal) (key : List Nat) :=
  (choices g.available).all fun other =>
    decide (key.length ≤ other.length) || !separates g other

def verify (g : Goal) (data : List Reading) (key : List Nat) :=
  decide (data = g.cases.map Case.expected) && wellFormed g && live g &&
    decide (key.Sublist g.available) && separates g key && minimal g key

structure Qualified (g : Goal) (data : List Reading) (key : List Nat) : Prop where
  bound : data = g.cases.map Case.expected
  shaped : wellFormed g = true
  allowed : key.Sublist g.available
  adequate : Adequate (fun a : Member g => observe key a.val) (fun a => a.val.claim)
  invariant : Sufficient (fun a : Member g => a.val.claim) (fun a => observe key a.val)
  least : ∀ other : List Nat, other.Sublist g.available → Exact g other → key.length ≤ other.length

theorem sound {g : Goal} {data : List Reading} {key : List Nat}
    (ok : verify g data key = true) : Qualified g data key := by
  simp only [verify,Bool.and_eq_true,decide_eq_true_eq,live,List.any_eq_true,
    separates_iff,minimal,List.all_eq_true] at ok
  obtain ⟨⟨⟨⟨⟨bound,shape⟩,a,ha,b,hb,diff⟩,allowed⟩,eq⟩,best⟩ := ok
  refine ⟨bound,shape,allowed,⟨fun x y => (eq x y).mp,⟨⟨a,ha⟩,⟨b,hb⟩,diff⟩⟩,
    fun x y => (eq x y).mpr,?_⟩
  intro other sub good
  have h := best other (complete sub)
  simpa [(separates_iff g other).mpr good] using h

section
variable {W D F R I : Type}

/-- Removing all newly committed worlds recovers exactly the authorized past. -/
theorem past (p : Policy W D F R) (next : W → I → W) (s t : Cursor W D F R)
    (xs : List I) (ok : Segment p next s xs t) :
    t.state.committedRev.drop xs.length = s.state.committedRev := by
  induction xs generalizing s with
  | nil => rw [← ok.1]; rfl
  | cons i xs ih =>
    obtain ⟨m,first,rest⟩ := (cut p next s t [i] xs).mp ok
    rw [List.length_cons,← List.drop_drop,ih m rest]
    obtain ⟨eq,len⟩ := first
    rw [← eq] at len ⊢
    simp only [advance] at len ⊢
    split
    · simp only [FirstStop.push,accept] at len ⊢
      split <;> simp_all
    · simp_all

structure Run (W D F R I : Type) where
  name : String
  request : Request W D F R I

def readRun (measure : List W → Signals) (r : Run W D F R I) : Reading :=
  let q := r.request
  ⟨r.name,measure (q.finish.state.committedRev.take q.tape.length).reverse⟩

variable [DecidableEq W] [DecidableEq D] [DecidableEq F] [DecidableEq R]

/-- One measurement function is shared across the entire family. It receives
    only the committed suffix, in time order, without labels or case names. -/
def replay (g : Goal) (runs : List (Run W D F R I)) (fires : W → Bool)
    (measure : List W → Signals) (key : List Nat) :=
  (runs.all fun r => check r.request && active r.request fires &&
    decide (r.request.tape.length = g.ticks)) &&
  verify g (runs.map (readRun measure)) key

theorem replay_sound (g : Goal) (runs : List (Run W D F R I)) (fires : W → Bool)
    (measure : List W → Signals) (key : List Nat)
    (ok : replay g runs fires measure key = true) :
    Qualified g (runs.map (readRun measure)) key ∧
    ∀ r ∈ runs, let q := r.request
      Segment q.policy q.transition q.start q.tape q.finish ∧ q.tape.length = g.ticks ∧
      q.finish.state.committedRev.drop g.ticks = q.start.state.committedRev ∧
      ∃ w ∈ q.finish.state.committedRev.take g.ticks, fires w = true := by
  obtain ⟨all,cert⟩ := Bool.and_eq_true_iff.mp ok
  refine ⟨sound cert,?_⟩
  intro r mem
  obtain ⟨s,h⟩ := Bool.and_eq_true_iff.mp (List.all_eq_true.mp all r mem)
  obtain ⟨seg,_,hit⟩ := activated r.request fires s
  dsimp only
  rw [← of_decide_eq_true h]
  exact ⟨seg,rfl,past _ _ _ _ _ seg,hit⟩

end

structure Trial where
  goal : Goal
  data : List Reading

instance : CertGoal Trial where
  Valid t := ∃ key, Qualified t.goal t.data key

instance : CertChecker Trial (List Nat) where
  check t key := verify t.goal t.data key
  sound _ key ok := ⟨key,sound ok⟩

/-- Collision certificates rule out *any* deterministic postprocessing. -/
theorem blind (g : Goal) (key : List Nat) (a b : Member g)
    (same : observe key a.val = observe key b.val) (diff : a.val.claim ≠ b.val.claim)
    (post : Signals → K) :
    ¬ Sufficient (fun x : Member g => post (observe key x.val)) (fun x => x.val.claim) :=
  impossible (view := fun x => observe key x.val) _ (fun _ _ eq => congrArg post eq)
    (a := a) (b := b) same diff

/-- The two-tick reference profile. The runner independently obtains readings
    from unmodified and mutated source. -/
def flow (name : String) (d e : Int) : Case :=
  let heat := fun t : Int => [20-t,20,20,20,20+t]
  let measure := fun f : List Int → Int => [f (heat d), f (heat e)]
  ⟨⟨name,[measure List.sum,measure (fun xs => (xs.map fun x => x*x).sum),
    measure (fun xs => (xs.zipIdx.map fun (x,i) => x*i).sum)]⟩,name⟩

def transfer : Goal :=
  ⟨[flow "forward" 1 2,flow "idle" 0 0,flow "backward" (-1) (-2),flow "late" 0 2],2,3,[0,1,2]⟩

theorem transfer_blind (post : Signals → K) :
    ¬ Sufficient (fun x : Member transfer => post (observe [0,1] x.val))
      (fun x => x.val.claim) :=
  blind transfer [0,1] ⟨flow "forward" 1 2,by simp [transfer]⟩
    ⟨flow "backward" (-1) (-2),by simp [transfer]⟩ (by decide) (by decide) post

theorem transfer_minimum :
    Qualified transfer (transfer.cases.map Case.expected) [2] :=
  sound (by decide)

theorem wider_limit :
    let a := [21,19,19,21,20]
    let b := [19,21,21,19,20]
    let squares := fun xs : List Nat => (xs.map (fun q => q*q)).sum
    let weighted := fun xs : List Nat => (xs.zipIdx.map (fun (q,i) => i*q)).sum
    a ≠ b ∧ a.sum = b.sum ∧ squares a = squares b ∧ weighted a = weighted b := by decide

end WrelaVerify.History.Discrimination
