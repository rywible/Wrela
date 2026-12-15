/- Exact wall-time accounting in microseconds. The hardware timebase
   and the proper tick counter live in different domains. -/
import Std
namespace WrelaVerify.TimeBridge

def quantum : Nat := 50000
def one : Nat := 65536
def C : Nat := quantum * one

structure Credit where
  p : Nat
  q : Nat
  deriving Repr, DecidableEq, BEq

def Credit.valid (c : Credit) : Bool := c.p < c.q && Nat.gcd c.p c.q == 1

def reduce (p q : Nat) : Credit := ⟨p / Nat.gcd p q, q / Nat.gcd p q⟩

theorem reduce_exact (p q : Nat) (h : p < q) :
    (reduce p q).valid = true ∧
    (reduce p q).p * q = p * (reduce p q).q := by
  have pos : 0 < q := by omega
  have g := Nat.gcd_pos_of_pos_right p pos
  have a := Nat.div_mul_cancel (Nat.gcd_dvd_left p q)
  have b := Nat.div_mul_cancel (Nat.gcd_dvd_right p q)
  constructor
  · simp only [Credit.valid, reduce, Bool.and_eq_true, beq_iff_eq]
    refine ⟨decide_eq_true (Nat.lt_of_mul_lt_mul_right (a := Nat.gcd p q) ?_), ?_⟩
    · rw [a,b]
      exact h
    exact Nat.gcd_div_gcd_div_gcd_of_pos_right pos
  · simp only [reduce]
    apply Nat.mul_right_cancel g
    rw [Nat.mul_right_comm, a, Nat.mul_assoc, b]

/-- One Euclidean division for any requested prefix, including an empty
    batch. The result fraction is in microseconds, independent of the rate. -/
def batch (c : Credit) (g ticks : Nat) : Nat × Credit :=
  let n := c.p * g + C * ticks * c.q
  let d := c.q * g
  (n / d, reduce (n % d) d)

theorem batch_exact (c : Credit) (g k : Nat) (ok : c.valid) (rate : 0 < g) :
    let r := batch c g k
    r.2.valid = true ∧
    (r.1 * r.2.q + r.2.p) * (c.q*g) =
      (c.p*g + C*k*c.q) * r.2.q := by
  simp only [Credit.valid,Bool.and_eq_true,decide_eq_true_eq] at ok
  have lt : c.p < c.q := ok.1
  let n := c.p*g + C*k*c.q
  let d := c.q*g
  have hd : 0 < d := Nat.mul_pos (by omega) rate
  have h := reduce_exact _ _ (Nat.mod_lt n hd)
  refine ⟨h.1, ?_⟩
  let f := reduce (n%d) d
  change (n/d*f.q+f.p)*d = n*f.q
  rw [Nat.add_mul, Nat.mul_right_comm, Nat.mul_comm (n/d) d, h.2, ← Nat.add_mul,
      Nat.div_add_mod]

/-- A palette denominator must account for the entry credit even if no
    new rate produces that denominator. -/
def covers (l : Nat) (c : Credit) : Bool := c.valid && 0 < l && l % c.q == 0

def units (l : Nat) (c : Credit) : Nat := c.p * (l/c.q)

theorem entry_exact {l : Nat} {c : Credit} (h : covers l c) :
    units l c < l ∧ units l c * c.q = c.p * l := by
  simp only [covers, Credit.valid, Bool.and_eq_true, decide_eq_true_eq, beq_iff_eq] at h
  have d := Nat.div_mul_cancel (Nat.dvd_of_mod_eq_zero h.2)
  have pos : 0 < l / c.q := by
    by_cases hz : l/c.q = 0
    · rw [hz, Nat.zero_mul] at d
      omega
    exact Nat.pos_iff_ne_zero.mpr hz
  constructor
  · have b := Nat.mul_lt_mul_of_pos_left h.1.1.1 pos
    rw [d, Nat.mul_comm] at b
    exact b
  · unfold units
    rw [Nat.mul_assoc, d]

def increment (l g : Nat) := C*l/g
def allowed (l g : Nat) : Bool := 0 < g && g < 2^32 && (C*l)%g == 0

theorem ideal {l g : Nat} (h : allowed l g) : increment l g * g = C*l := by
  simp only [allowed,Bool.and_eq_true,beq_iff_eq] at h
  exact Nat.div_mul_cancel (Nat.dvd_of_mod_eq_zero h.2)

def runCredit (l u : Nat) : List Nat → Nat × Nat
  | [] => (0,u)
  | g :: gs =>
    let v := u + increment l g
    let r := runCredit l (v%l) gs
    (v/l + r.1, r.2)

/-- Exact integral in 1/l microsecond units for an arbitrary contiguous
    interval. Together with ideal this covers mixed rates and reversals. -/
theorem integral (l u : Nat) (gs : List Nat) (h : u < l) :
    let r := runCredit l u gs
    r.2 < l ∧ r.1*l+r.2 = u + (gs.map (increment l)).sum := by
  induction gs generalizing u with
  | nil => simp [runCredit,h]
  | cons g gs ih =>
    let v := u + increment l g
    have step := ih (v%l) (Nat.mod_lt _ (by omega))
    simp only [runCredit,List.map_cons,List.sum_cons,Nat.add_mul]
    refine ⟨step.1, ?_⟩
    rw [Nat.add_assoc, step.2, ← Nat.add_assoc, Nat.mul_comm (v/l) l, Nat.div_add_mod]
    exact Nat.add_assoc _ _ _

theorem interval_error (l u : Nat) (gs : List Nat) (h : u < l) :
    let measured := (runCredit l u gs).1*l
    let requested := (gs.map (increment l)).sum
    measured < requested+l ∧ requested < measured+l := by
  have t := integral l u gs h
  dsimp only at t ⊢
  omega


theorem uniform_prefix {l u : Nat} (g n : Nat) (h : u < l) :
    runCredit l u (List.replicate n g) =
    ((u+n*increment l g)/l,(u+n*increment l g)%l) := by
  have t := integral l u (List.replicate n g) h
  simp only [List.map_replicate,List.sum_replicate_nat] at t
  obtain ⟨bound, eq⟩ := t
  rw [← eq,Nat.add_comm (_ * l),Nat.add_mul_div_right _ _ (by omega),
    Nat.div_eq_of_lt bound, Nat.zero_add, Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt bound]

theorem tick_width {l u : Nat} (g : Nat) (h : u < l) (budget : (C+1)*l ≤ 2^128) :
    u+increment l g < 2^128 ∧ (u+increment l g)/l ≤ C ∧
    (u+increment l g)/l < 2^32 := by
  have t : u+increment l g < (C+1)*l := by
    rw [Nat.add_mul,Nat.one_mul,Nat.add_comm (C*l)]
    exact Nat.add_lt_add_of_lt_of_le h (Nat.div_le_self _ _)
  have d := (Nat.div_lt_iff_lt_mul (show 0<l by omega)).mpr t
  have : C < 2^32 := by decide
  omega

theorem exact_palette_tick {l u g : Nat} (a : allowed l g) :
    ((u + increment l g) / l * l + (u + increment l g) % l) * g =
      u*g + C*l := by
  rw [Nat.mul_comm _ l,Nat.div_add_mod,Nat.add_mul,ideal a]

theorem batch_width {l u g n : Nat} (h : u < l) (budget : (1+n*C)*l ≤ 2^128) :
    u + n * increment l g < 2^128 := by
  apply Nat.lt_of_lt_of_le _ budget
  rw [Nat.add_mul,Nat.one_mul,Nat.mul_assoc]
  exact Nat.add_lt_add_of_lt_of_le h (Nat.mul_le_mul_left _ (Nat.div_le_self _ _))


end WrelaVerify.TimeBridge
