import WrelaVerify.History

namespace WrelaVerify.Architecture
open WrelaVerify.History

-- A vertex stores its library level, topological position and module name.
abbrev Vertex := Nat × Nat × String
abbrev Graph := List (Vertex × Vertex)

def Allowed (a b : Vertex) : Prop :=
  b.1 ≤ a.1 ∧ b.2.1 < a.2.1

def Checks (g : Graph) : Bool :=
  g.all fun e => decide (e.2.1 ≤ e.1.1 ∧ e.2.2.1 < e.1.2.1)

inductive Path (g : Graph) : Vertex → Vertex → Prop
  | direct {a b} : (a,b) ∈ g → Path g a b
  | via {a b c} : (a,b) ∈ g → Path g b c → Path g a c

variable {g : Graph} {a b : Vertex}

theorem direct_ok (ok : Checks g = true) (e : (a,b) ∈ g) : Allowed a b :=
  by unfold Allowed; exact of_decide_eq_true (List.all_eq_true.mp ok _ e)

theorem paths (ok : Checks g = true) (p : Path g a b) : Allowed a b := by
  induction p with
  | direct e => exact direct_ok ok e
  | via e _ ih =>
    have h := direct_ok ok e
    exact ⟨Nat.le_trans ih.1 h.1, Nat.lt_trans ih.2 h.2⟩

theorem acyclic (ok : Checks g = true) (v : Vertex) : ¬ Path g v v :=
  fun p => Nat.lt_irrefl _ (paths ok p).2

theorem boundary (ok : Checks g = true) (higher : a.1 < b.1) : ¬ Path g a b :=
  fun p => Nat.not_le.mpr higher (paths ok p).1

-- Ports are the observable behavior required by each consumer. Include
-- timing, failures or state changes whenever they matter to the claim.
variable {X K A B : Type}
def Local (graph : Graph) (own : Vertex → X → A) (port : Vertex → X → B) : Prop :=
  ∀ v x y, own v x = own v y →
    (∀ u, (v,u) ∈ graph → port u x = port u y) → port v x = port v y

/-- If a module can read only its own input and its direct dependencies'
    ports, edits outside its dependency closure cannot change its port.
    An edit within the closure can also be hidden at a proved stable port. -/
theorem unaffected (ok : Checks g = true) {own : Vertex → X → A} {port : Vertex → X → B}
    (locality : Local g own port) (key : X → K) (v : Vertex)
    (stable : ∀ u, u = v ∨ Path g v u → Sufficient key (own u) ∨ Sufficient key (port u)) :
    Sufficient key (port v) := by
  suffices h : ∀ n w, w.2.1 = n → w = v ∨ Path g v w → Sufficient key (port w) from
    h _ v rfl (.inl rfl)
  intro n
  induction n using Nat.strongRecOn with
  | ind n ih =>
    intro w rank inside
    rcases stable w inside with same | exactPort
    · intro x y eq
      apply locality w x y (same x y eq)
      intro u edge
      have lt := (direct_ok ok edge).2
      rw [rank] at lt
      have extend : ∀ {a b}, Path g a b → (b,u) ∈ g → Path g a u := by
        intro a b path
        induction path with
        | direct e => exact fun last => .via e (.direct last)
        | via e _ go => exact fun last => .via e (go last)
      apply ih _ lt u rfl _ x y eq
      rcases inside with rfl | p
      · exact .inr (.direct edge)
      · exact .inr (extend p edge)
    · exact exactPort

/-- Interior invariance under all changes outside the selected layers. -/
theorem lower_independent (ok : Checks g = true) {own : Vertex → X → A}
    {port : Vertex → X → B} (locality : Local g own port) (key : X → K)
    (v : Vertex) (stable : ∀ u, u.1 ≤ v.1 → Sufficient key (own u)) :
    Sufficient key (port v) := by
  apply unaffected ok locality key v
  intro u p
  left
  apply stable u
  rcases p with rfl | path
  · exact Nat.le_refl _
  · exact (paths ok path).1

-- Removing the locality premise makes the statement false. The module
-- has no declared dependencies yet reads an undeclared Boolean directly.
theorem ambient_counterexample :
    Checks [] = true ∧ Sufficient (fun _ : Bool => ()) (fun _ => ()) ∧
    ¬ Sufficient (fun _ : Bool => ()) (id : Bool → Bool) :=
  ⟨rfl, fun _ _ _ => rfl, fun h => Bool.false_ne_true (h false true rfl)⟩

/-- A certified impact set contains the edits and is closed under reverse
    dependencies. It may overestimate. The caller supplies complete reads. -/
def Closed (graph : Graph) (dirty : Vertex → Bool) :=
  graph.all fun e => !dirty e.2 || dirty e.1

theorem impact (closed : Closed g dirty = true) (p : Path g a b)
    (hit : dirty b = true) : dirty a = true := by
  induction p with
  | direct edge => simpa [hit] using List.all_eq_true.mp closed _ edge
  | via edge _ ih => simpa [ih hit] using List.all_eq_true.mp closed _ edge

theorem reuse (ok : Checks g = true) (closed : Closed g dirty = true)
    {own : Vertex → X → A} {port : Vertex → X → B}
    (locality : Local g own port) (key : X → K)
    (inputs : ∀ u, dirty u = false → Sufficient key (own u))
    (clean : dirty a = false) : Sufficient key (port a) := by
  apply unaffected ok locality key a
  intro u p
  left
  apply inputs
  rcases p with rfl | path
  · exact clean
  · cases h : dirty u with
    | false => rfl
    | true => exact Bool.noConfusion (clean.symm.trans (impact closed path h))

end WrelaVerify.Architecture
