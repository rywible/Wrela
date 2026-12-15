import WrelaVerify.TwinReplay

/- Keep one bounded sequence per linked source, independent of the
   checked owner. Inputs are sampled only on demand. The remaining
   schedule runs once before the next sample. -/
namespace WrelaVerify.Twin
open WrelaLang WrelaCore Projection

def track (p : TypedDeclProg) (l : SoaLayout) : Nat → Thunk Mem → List (Thunk Mem)
  | 0,_ => []
  | n+1,m =>
    let here := Thunk.mk fun _ => atEntry p l (policySlot p) m.get
    here :: track p l n (Thunk.mk fun _ => finish p l m.get here.get)

def common (v : View) (j : Nat) : List (Thunk Mem) → List (Thunk Mem) → Nat
  | x::xs,y::ys => if equalOn v x.get y.get then common v (j+1) xs ys else j
  | _,_ => j

theorem common_exact (p q : TypedDeclProg) (l r : SoaLayout) (i n j : Nat)
    (a b : Thunk Mem) :
    common (packets p l i) j (track p l n a) (track q r n b) =
      scanUntil p q l r i n j a.get b.get := by
  induction n generalizing j a b with
  | zero => rfl
  | succ n ih =>
    rw [scan_step,track,track,common]
    simp only [Thunk.get,ih,finish_entry]
    rfl

/-- Bound retained memory independently of the requested horizon.
    A long run or large state uses the streaming checker. -/
def retain (l : SoaLayout) (n : Nat) : Bool :=
  n ≤ 8 && n * (l.memLayout.stateBytes + l.memLayout.inputBytes + l.memLayout.outputBytes +
    l.memLayout.tableBytes + l.memLayout.scratchBytes + l.memLayout.evalBytes) ≤ 1048576

def capture (p : TypedDeclProg) (l : SoaLayout) (n : Nat) :=
  if retain l n then some (track p l n (Thunk.mk fun _ => initDeclMem p l))
  else none

structure Track (p : TypedDeclProg) (l : SoaLayout) (n : Nat) where
  entries : Option (List (Thunk Mem))
  valid : entries = capture p l n

def trackAt (p : TypedDeclProg) (l : SoaLayout) (n : Nat) : Track p l n := ⟨capture p l n,rfl⟩

variable {p q : TypedDeclProg} {l r : SoaLayout} {n : Nat}

def compare (a : Track p l n) (b : Track q r n) (i : Nat) : Nat :=
  match a.entries,b.entries with
  | some x,some y => common (packets p l i) 0 x y
  | _,_ => matched p q l r i n

theorem compare_exact (a : Track p l n) (b : Track q r n) (i : Nat) :
    compare a b i = matched p q l r i n := by
  rw [compare,a.valid,b.valid,capture,capture]
  by_cases x : retain l n <;> by_cases y : retain r n <;>
    simp only [x,y,↓reduceIte,common_exact,matched] <;> rfl

theorem tracked (a : Track p l n) (b : Track q r n) (ok : certify p q l r)
    (i : Nat) (valid : i < ownerCount p l) :
    Private p q l r i (compare a b i) := by
  rw [compare_exact]
  exact replay p q l r ok i valid n

end WrelaVerify.Twin
