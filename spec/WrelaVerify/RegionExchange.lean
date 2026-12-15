/- W2 spatial addressing, W3 transit and W4 integer advection.
   Each result states its own domain. No assumptions about storage order. -/
import Std

namespace WrelaVerify.RegionExchange

/-- Global signed metres, a mathematical floor page and an unsigned
    within-page offset. Covers negative powers of two at boundaries. -/
theorem address (x k : Int) (pos : 0 < k) :
    k*(x/k) ≤ x ∧ x < k*(x/k+1) ∧
    0 ≤ x%k ∧ x%k < k ∧ k*(x/k) + x%k = x := by
  have := Int.emod_add_mul_ediv x k
  have := Int.emod_nonneg x (by omega : k ≠ 0)
  have := Int.emod_lt_of_pos x pos
  rw [Int.mul_add,Int.mul_one]
  omega

theorem unique (x p k : Int) (pos : 0 < k)
    (lo : k*p ≤ x) (hi : x < k*(p+1)) :
    p = x/k ∧ x-k*p = x%k := by
  obtain ⟨a,b,_,_,e⟩ := address x k pos
  have u : p = x/k := by
    rcases Int.lt_trichotomy p (x/k) with h|h|h
    · have := Int.mul_le_mul_of_nonneg_left (show p+1 ≤ x/k by omega) (Int.le_of_lt pos)
      omega
    · exact h
    · have := Int.mul_le_mul_of_nonneg_left (show x/k+1 ≤ p by omega) (Int.le_of_lt pos)
      omega
  subst p
  exact ⟨rfl,by omega⟩

theorem page (x : Int) :
    16*(x/16) + x%16 = x ∧ 0 ≤ x%16 ∧ x%16 < 16 ∧
      x/16 = 2*(x/32) + (if x%32 < 16 then 0 else 1) := by
  split <;> omega

theorem boundary :
    (-1 : Int)/16 = -1 ∧ (-1 : Int)%16 = 15 ∧
    (-16 : Int)/16 = -1 ∧ (-17 : Int)/16 = -2 := by decide

def due (m c n d : Nat) := if m > 0 then (m*n+c)/d else 0
def residue (m c n d : Nat) := if m > 0 then (m*n+c)%d else 0

theorem credit {m c n d : Nat} (ok : c < d) (cfl : n ≤ d) :
    due m c n d ≤ m ∧ residue m c n d < d ∧
    d * due m c n d + residue m c n d = m*n + if m > 0 then c else 0 := by
  have pos : 0 < d := by omega
  by_cases z : m = 0
  · simp [due,residue,z,pos]
  · simp only [due,residue,ite_eq_left (Nat.pos_of_ne_zero z)]
    refine ⟨?_,Nat.mod_lt _ pos,Nat.div_add_mod _ _⟩
    apply (Nat.div_le_iff_le_mul pos).mpr
    have := Nat.mul_le_mul_left m cfl
    omega

theorem debit {m c n d a : Nat} (ok : c < d) (cfl : n ≤ d)
    (accepted : a ≤ due m c n d) :
    (m-a)+a=m ∧ (m=0 → a=0) ∧
    (if m-a > 0 then residue m c n d else 0) < d := by
  obtain ⟨h,r,_⟩ := credit (m:=m) ok cfl
  split <;> omega

theorem offer_width {m c n d : Nat} (bound : m ≤ 1310720)
    (ok : c < d) (cfl : n ≤ d) (den : d ≤ 1024) :
    m*n+c < 2^31 := by
  have := Nat.mul_le_mul bound (show n ≤ 1024 by omega)
  omega

/-- Histories split on source exhaustion or face reconfiguration.
    The bound prices proposed units before receiver rejection. -/
inductive History (d : Nat) : Nat → Nat → Nat → Prop
  | start : History d 0 0 0
  | proposal {q x c m n : Nat} (prev : History d q x c) (live : 0 < m)
      (cfl : n ≤ d) :
      History d (q + due m c n d) (x + m*n) (residue m c n d)

theorem drift {d q x c : Nat} (pos : d > 0) (h : History d q x c) :
    q*d+c = x ∧ c < d ∧ x/d = q := by
  induction h with
  | start => simp [pos]
  | @proposal q x c m n prev live cfl ih =>
    obtain ⟨_,r,e⟩ := credit (m:=m) ih.2.1 cfl
    rw [ite_eq_left live,Nat.mul_comm d] at e
    have eq : (q + due m c n d)*d + residue m c n d = x + m*n := by
      rw [Nat.add_mul]
      omega
    refine ⟨eq,r,?_⟩
    exact ((Nat.div_mod_unique (d:=q + due m c n d) (c:=residue m c n d) pos).mpr
      ⟨by rw [Nat.mul_comm d]; omega,r⟩).1

def choose : Nat → Nat → Nat
  | 0, 0 => 1
  | 0, _+1 => 0
  | _+1, 0 => 1
  | j+1, r+1 => choose j (r+1) + choose j r

def pulse (k j r : Nat) := 2^(k-j)*choose j r

theorem outside {j r : Nat} (h : j < r) : choose j r = 0 := by
  induction j generalizing r with
  | zero => cases r <;> simp [choose] <;> omega
  | succ j ih =>
    cases r with
    | zero => omega
    | succ r => rw [choose,ih (by omega),ih (by omega)]

theorem integral (k j r : Nat) (early : j < k) :
    pulse k j r = 2 * (2^(k-(j+1))*choose j r) := by
  unfold pulse
  rw [show k-j = k-(j+1)+1 by omega,Nat.pow_succ]
  ac_rfl

/-- Both integer halves used by the actual fixed-carrier step, including
    the residual carried into the following proposal. -/
theorem halves (k j r : Nat) (early : j < k) :
    let x := pulse k j r
    due x 0 1 2 = 2^(k-(j+1))*choose j r ∧
    x - due x 0 1 2 = 2^(k-(j+1))*choose j r ∧
    residue x 0 1 2 = 0 := by
  dsimp only [due,residue]
  rw [integral k j r early]
  simp only [Nat.mul_one,Nat.add_zero]
  split <;> omega

theorem pascal (k j r : Nat) (early : j < k) :
    let x := pulse k j r
    x - due x 0 1 2 + (if r = 0 then 0 else due (pulse k j (r-1)) 0 1 2) =
      pulse k (j+1) r := by
  dsimp only
  rw [(halves k j r early).2.1,(halves k j (r-1) early).1]
  have z : choose j 0 = 1 := by cases j <;> rfl
  cases r <;> simp [pulse,choose,z,Nat.mul_add]

theorem reference : (List.range 5).map (pulse 4 4) = [1,4,6,4,1] := by decide

/-- Retain subface inventories, even when the exposed aggregate is
    restricted. Changing representation does not settle a flight. -/
structure Quad where
  a : Nat
  b : Nat
  c : Nat
  d : Nat
  deriving DecidableEq

def restrict (s : Quad) := s.a+s.b+s.c+s.d
def prolong (s : Nat) : Quad :=
  ⟨(s+3)/4,(s+2)/4,(s+1)/4,s/4⟩

theorem roundtrip (s : Nat) : restrict (prolong s) = s := by
  unfold restrict prolong
  simp only
  omega

theorem lost_outlet : ∃ x y : Quad, restrict x = restrict y ∧ x.a ≠ y.a := by
  exact ⟨⟨4,0,0,0⟩,⟨0,4,0,0⟩,rfl,by decide⟩

/-- One reserved subface with one in-flight transfer. Every subsequent
    request must name the same interval and version until settlement.
    Higher-level storage supplies a distinct slot for each face key. -/
structure Lane where
  key : Nat
  deadline : Nat
  capacity : Nat
  free : Nat
  inflight : Nat
  received : Nat
  deriving DecidableEq

def counted (s : Lane) := s.free + s.inflight + s.received
def fits (s : Lane) := s.inflight + s.received ≤ s.capacity

def send (s : Lane) (units : Nat) : Lane :=
  { s with free := s.free-units, inflight := s.inflight+units }

def deliver (s : Lane) (key now : Nat) : Lane :=
  if key = s.key ∧ now = s.deadline then
    { s with inflight := 0, received := s.received+s.inflight }
  else s

theorem reserve (s : Lane) (a : Nat) (before : fits s)
    (available : a ≤ s.free) (room : a ≤ s.capacity-s.received-s.inflight) :
    fits (send s a) ∧ counted (send s a) = counted s ∧
      (send s a).received = s.received := by
  simp [fits,counted,send] at *
  omega

theorem receipt (s : Lane) (key t : Nat) :
    (fits s → fits (deliver s key t)) ∧ counted (deliver s key t) = counted s ∧
    deliver (deliver s key t) key t = deliver s key t := by
  unfold deliver
  split
  · simp [counted,fits]
    omega
  · simp

theorem stale (s : Lane) (key t : Nat) (h : key ≠ s.key ∨ t ≠ s.deadline) :
    deliver s key t = s := by
  unfold deliver
  split <;> simp_all <;> omega

theorem paired (x : Quad) (source : Nat) (paid : restrict x ≤ source) :
    (source - restrict x) + x.a + x.b + x.c + x.d = source := by
  unfold restrict at *
  omega

theorem witness :
    let x : Quad := ⟨2,0,7,1⟩
    restrict x = 10 ∧ 13-restrict x = 3 := by decide

end WrelaVerify.RegionExchange
