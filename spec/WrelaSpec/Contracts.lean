/-
  WrelaSpec.Contracts — relational attribute contracts and the
  E8/Hamming/Morton/SDF mathematical kernels.

  Sources (facts only, see README): E8 lattice and extended
  Hamming [8,4,4] codewords (Conway–Sloane via the E8 lattice
  reference), Morton/Z-order bit interleaving.
-/
import WrelaSpec.Gen
import WrelaSpec.Eval

namespace WrelaSpec

/-! Relational contracts for function-generating attributes. -/

/-- `@reversible`: `g` undoes `f` on both sides. -/
def Reversible (f g : α → α) : Prop :=
  ∀ s, g (f s) = s ∧ f (g s) = s

/-- XOR-with-mask is an involution, hence reversible. -/
theorem reversible_xor (k : UInt8) :
    Reversible (fun s : UInt8 => s ^^^ k) (fun s : UInt8 => s ^^^ k) := by
  intro s
  show (s ^^^ k) ^^^ k = s ∧ (s ^^^ k) ^^^ k = s
  exact ⟨by rw [UInt8.xor_assoc, UInt8.xor_self, UInt8.xor_zero],
    by rw [UInt8.xor_assoc, UInt8.xor_self, UInt8.xor_zero]⟩

/-- Wrapping addition/subtraction on `UInt8` are reversible pairs. -/
theorem reversible_add_sub (k : UInt8) :
    Reversible (fun s : UInt8 => s + k) (fun s : UInt8 => s - k) := by
  intro s
  exact ⟨UInt8.add_sub_cancel s k, UInt8.sub_add_cancel s k⟩

/-- `@bounds_fn`: `f` maps `[lo, hi]` into itself. -/
def BoundsFn (lo hi : Int) (f : Int → Int) : Prop :=
  ∀ x, lo ≤ x → x ≤ hi → lo ≤ f x ∧ f x ≤ hi

/-- The clamp function into `[lo, hi]`. -/
def clampInt (lo hi x : Int) : Int :=
  if x < lo then lo else if hi < x then hi else x

theorem boundsFn_clamp (lo hi : Int) (h : lo ≤ hi) :
    BoundsFn lo hi (clampInt lo hi) := by
  intro x hx1 hx2
  unfold clampInt
  split <;> omega

/-! E8 lattice kernel (scaled by 2, integer coordinates).

    `Vec8` is an integer 8-vector. The scaled E8 lattice is
    `{y : all coords even, sum ≡ 0 (mod 4)} ∪ {y : all coords odd,
    sum ≡ 0 (mod 4)}` (i.e. `2·E8` for `E8 = D8 ∪ (D8 + ½⁸)`). -/

abbrev Vec8 := Int × Int × Int × Int × Int × Int × Int × Int

def sum8 (v : Vec8) : Int :=
  v.1 + v.2.1 + v.2.2.1 + v.2.2.2.1 + v.2.2.2.2.1 + v.2.2.2.2.2.1 +
    v.2.2.2.2.2.2.1 + v.2.2.2.2.2.2.2

/-- Squared Euclidean distance. -/
def dist2 (v w : Vec8) : Int :=
  (v.1 - w.1) * (v.1 - w.1) + (v.2.1 - w.2.1) * (v.2.1 - w.2.1) +
  (v.2.2.1 - w.2.2.1) * (v.2.2.1 - w.2.2.1) +
  (v.2.2.2.1 - w.2.2.2.1) * (v.2.2.2.1 - w.2.2.2.1) +
  (v.2.2.2.2.1 - w.2.2.2.2.1) * (v.2.2.2.2.1 - w.2.2.2.2.1) +
  (v.2.2.2.2.2.1 - w.2.2.2.2.2.1) * (v.2.2.2.2.2.1 - w.2.2.2.2.2.1) +
  (v.2.2.2.2.2.2.1 - w.2.2.2.2.2.2.1) *
    (v.2.2.2.2.2.2.1 - w.2.2.2.2.2.2.1) +
  (v.2.2.2.2.2.2.2 - w.2.2.2.2.2.2.2) *
    (v.2.2.2.2.2.2.2 - w.2.2.2.2.2.2.2)

def evenInt (x : Int) : Prop := x % 2 = 0

def oddInt (x : Int) : Prop := x % 2 = 1

/-- Membership in the scaled E8 lattice `2·E8`. -/
abbrev inE8Scaled (v : Vec8) : Prop :=
  ((evenInt v.1 ∧ evenInt v.2.1 ∧ evenInt v.2.2.1 ∧
      evenInt v.2.2.2.1 ∧ evenInt v.2.2.2.2.1 ∧
      evenInt v.2.2.2.2.2.1 ∧ evenInt v.2.2.2.2.2.2.1 ∧
      evenInt v.2.2.2.2.2.2.2) ∨
    (oddInt v.1 ∧ oddInt v.2.1 ∧ oddInt v.2.2.1 ∧
      oddInt v.2.2.2.1 ∧ oddInt v.2.2.2.2.1 ∧
      oddInt v.2.2.2.2.2.1 ∧ oddInt v.2.2.2.2.2.2.1 ∧
      oddInt v.2.2.2.2.2.2.2)) ∧
  sum8 v % 4 = 0

/-- Apply a coordinate function to all 8 coordinates. -/
def apply8 (f : Int → Int) (v : Vec8) : Vec8 :=
  match v with
  | (a, b, c, d, e, g, h, i) => (f a, f b, f c, f d, f e, f g, f h, f i)

/-- Round down to the nearest even integer. -/
def roundEven (x : Int) : Int := if x % 2 = 0 then x else x - 1

/-- Round up to the nearest odd integer. -/
def roundOdd (x : Int) : Int := if x % 2 = 0 then x + 1 else x

theorem evenInt_roundEven (x : Int) : evenInt (roundEven x) := by
  unfold evenInt roundEven
  by_cases h : x % 2 = 0 <;> simp [h] <;> omega

theorem oddInt_roundOdd (x : Int) : oddInt (roundOdd x) := by
  unfold oddInt roundOdd
  by_cases h : x % 2 = 0 <;> simp [h] <;> omega

theorem roundEven_sub (x : Int) :
    roundEven x - x = 0 ∨ roundEven x - x = -1 := by
  unfold roundEven
  by_cases h : x % 2 = 0 <;> simp [h] <;> omega

theorem roundOdd_sub (x : Int) :
    roundOdd x - x = 0 ∨ roundOdd x - x = 1 := by
  unfold roundOdd
  by_cases h : x % 2 = 0 <;> simp [h] <;> omega

theorem roundEven_abs_le (x : Int) :
    (roundEven x - x) * (roundEven x - x) ≤ 1 := by
  rcases roundEven_sub x with h | h <;> rw [h] <;> decide

theorem roundOdd_abs_le (x : Int) :
    (roundOdd x - x) * (roundOdd x - x) ≤ 1 := by
  rcases roundOdd_sub x with h | h <;> rw [h] <;> decide

/-- Square-expansion identity used throughout the optimality
    proof. -/
theorem sq_expand (w r v : Int) :
    (w - v) * (w - v) =
      (r - v) * (r - v) + ((w - r) * (w - r) + (w - r) * (r - v) +
        (w - r) * (r - v)) := by
  have hdecomp : w - v = (r - v) + (w - r) := by omega
  rw [hdecomp]
  have hcomm : (r - v) * (w - r) = (w - r) * (r - v) := Int.mul_comm _ _
  simp only [Int.add_mul, Int.mul_add]
  omega

theorem mul_self_nonneg (a : Int) : 0 ≤ a * a := by
  by_cases h : 0 ≤ a
  · exact Int.mul_nonneg h h
  · exact Int.mul_nonneg_of_nonpos_of_nonpos (by omega) (by omega)

/-- Adjust one coordinate of an 8-vector by `δ`. -/
def adjustCoord : Nat → Int → Vec8 → Vec8
  | 0, δ, v => (v.1 + δ, v.2)
  | 1, δ, v => (v.1, v.2.1 + δ, v.2.2)
  | 2, δ, v => (v.1, v.2.1, v.2.2.1 + δ, v.2.2.2)
  | 3, δ, v => (v.1, v.2.1, v.2.2.1, v.2.2.2.1 + δ, v.2.2.2.2)
  | 4, δ, v => (v.1, v.2.1, v.2.2.1, v.2.2.2.1, v.2.2.2.2.1 + δ,
      v.2.2.2.2.2)
  | 5, δ, v => (v.1, v.2.1, v.2.2.1, v.2.2.2.1, v.2.2.2.2.1,
      v.2.2.2.2.2.1 + δ, v.2.2.2.2.2.2)
  | 6, δ, v => (v.1, v.2.1, v.2.2.1, v.2.2.2.1, v.2.2.2.2.1,
      v.2.2.2.2.2.1, v.2.2.2.2.2.2.1 + δ, v.2.2.2.2.2.2.2)
  | 7, δ, v => (v.1, v.2.1, v.2.2.1, v.2.2.2.1, v.2.2.2.2.1,
      v.2.2.2.2.2.1, v.2.2.2.2.2.2.1, v.2.2.2.2.2.2.2 + δ)
  | _, δ, v => v

/-- The 16 one-coordinate ±2 adjustments of a vector. -/
def adjustCandidates (r : Vec8) : List Vec8 :=
  [adjustCoord 0 2 r, adjustCoord 0 (-2) r,
   adjustCoord 1 2 r, adjustCoord 1 (-2) r,
   adjustCoord 2 2 r, adjustCoord 2 (-2) r,
   adjustCoord 3 2 r, adjustCoord 3 (-2) r,
   adjustCoord 4 2 r, adjustCoord 4 (-2) r,
   adjustCoord 5 2 r, adjustCoord 5 (-2) r,
   adjustCoord 6 2 r, adjustCoord 6 (-2) r,
   adjustCoord 7 2 r, adjustCoord 7 (-2) r]

/-- Argmin of `dist2 · v` over a candidate list, folding from an
    initial accumulator. -/
def argminDist (v : Vec8) : List Vec8 → Vec8 → Vec8
  | [], acc => acc
  | c :: cs, acc =>
      argminDist v cs (if dist2 c v ≤ dist2 acc v then c else acc)

theorem argminDist_spec (v : Vec8) : ∀ (l : List Vec8) (acc : Vec8),
    argminDist v l acc ∈ acc :: l ∧
      dist2 (argminDist v l acc) v ≤ dist2 acc v ∧
      ∀ c ∈ l, dist2 (argminDist v l acc) v ≤ dist2 c v := by
  intro l
  induction l with
  | nil =>
      intro acc
      exact ⟨by simp [argminDist], by simp [argminDist], by simp⟩
  | cons a l ih =>
      intro acc
      show argminDist v l (if dist2 a v ≤ dist2 acc v then a else acc) ∈
          acc :: a :: l ∧
        dist2 (argminDist v l (if dist2 a v ≤ dist2 acc v then a else acc)) v ≤
          dist2 acc v ∧
        ∀ c ∈ a :: l,
          dist2 (argminDist v l (if dist2 a v ≤ dist2 acc v then a else acc)) v ≤
            dist2 c v
      have hacc : dist2 (if dist2 a v ≤ dist2 acc v then a else acc) v ≤
          dist2 acc v := by
        by_cases hle : dist2 a v ≤ dist2 acc v <;> simp [hle]
      have haccr : dist2 (if dist2 a v ≤ dist2 acc v then a else acc) v ≤
          dist2 a v := by
        by_cases hle : dist2 a v ≤ dist2 acc v <;> simp [hle] <;> omega
      obtain ⟨hmem, hleacc, hleall⟩ :=
        ih (if dist2 a v ≤ dist2 acc v then a else acc)
      refine ⟨?_, by omega, ?_⟩
      · by_cases hle : dist2 a v ≤ dist2 acc v
        · simp only [hle, if_true] at hmem ⊢
          exact List.mem_cons_of_mem acc hmem
        · simp only [hle, if_false] at hmem ⊢
          rcases List.mem_cons.mp hmem with h0 | hm
          · rw [h0]; simp
          · exact List.mem_cons_of_mem acc (List.mem_cons_of_mem a hm)
      · intro c hc
        simp only [List.mem_cons] at hc
        rcases hc with rfl | hc
        · omega
        · exact hleall c hc


/-- Coordinate extraction by index. -/
def coordOf : Nat → Vec8 → Int
  | 0, v => v.1
  | 1, v => v.2.1
  | 2, v => v.2.2.1
  | 3, v => v.2.2.2.1
  | 4, v => v.2.2.2.2.1
  | 5, v => v.2.2.2.2.2.1
  | 6, v => v.2.2.2.2.2.2.1
  | 7, v => v.2.2.2.2.2.2.2
  | _, v => v.1

/-- Coordinatewise subtraction. -/
def sub8 (v w : Vec8) : Vec8 :=
  match v, w with
  | (a, b, c, d, e, f, g, h), (a', b', c', d', e', f', g', h') =>
      (a - a', b - b', c - c', d - d', e - e', f - f', g - g', h - h')

/-- Coordinatewise addition. -/
def add8 (v w : Vec8) : Vec8 :=
  match v, w with
  | (a, b, c, d, e, f, g, h), (a', b', c', d', e', f', g', h') =>
      (a + a', b + b', c + c', d + d', e + e', f + f', g + g', h + h')

theorem sum8_eq_coordOf_sum (v : Vec8) :
    sum8 v = coordOf 0 v + coordOf 1 v + coordOf 2 v + coordOf 3 v +
      coordOf 4 v + coordOf 5 v + coordOf 6 v + coordOf 7 v := by
  obtain ⟨a, b, c, d, e, f, g, h⟩ := v
  rfl

theorem exists_coordOf_ne_zero (u : Vec8) (hu : sum8 u ≠ 0) :
    ∃ j, j < 8 ∧ coordOf j u ≠ 0 := by
  by_cases h0 : coordOf 0 u ≠ 0
  · exact ⟨0, by omega, h0⟩
  by_cases h1 : coordOf 1 u ≠ 0
  · exact ⟨1, by omega, h1⟩
  by_cases h2 : coordOf 2 u ≠ 0
  · exact ⟨2, by omega, h2⟩
  by_cases h3 : coordOf 3 u ≠ 0
  · exact ⟨3, by omega, h3⟩
  by_cases h4 : coordOf 4 u ≠ 0
  · exact ⟨4, by omega, h4⟩
  by_cases h5 : coordOf 5 u ≠ 0
  · exact ⟨5, by omega, h5⟩
  by_cases h6 : coordOf 6 u ≠ 0
  · exact ⟨6, by omega, h6⟩
  by_cases h7 : coordOf 7 u ≠ 0
  · exact ⟨7, by omega, h7⟩
  exfalso
  rw [sum8_eq_coordOf_sum] at hu
  omega

/-- Parity predicate for the even coset rounding. -/
def parityOkEven (r : Vec8) : Bool := (sum8 r / 2) % 2 == 0

/-- Parity predicate for the odd coset rounding. -/
def parityOkOdd (r : Vec8) : Bool := ((sum8 r - 8) / 2) % 2 == 0

/-- Nearest scaled-D8 point: round to even, fix parity by the
    cheapest one-coordinate ±2 adjustment when needed. -/
def snapEven (v : Vec8) : Vec8 :=
  let r := apply8 roundEven v
  if parityOkEven r then r
  else argminDist v (adjustCandidates r) (adjustCoord 0 2 r)

/-- Nearest shifted-coset point: round to odd, fix parity by the
    cheapest one-coordinate ±2 adjustment when needed. -/
def snapOdd (v : Vec8) : Vec8 :=
  let r := apply8 roundOdd v
  if parityOkOdd r then r
  else argminDist v (adjustCandidates r) (adjustCoord 0 2 r)

/-- The E8 snap: the closer of the two coset snaps. -/
def snap (v : Vec8) : Vec8 :=
  if dist2 (snapEven v) v ≤ dist2 (snapOdd v) v then snapEven v
  else snapOdd v

theorem apply8_roundEven_even (v : Vec8) :
    evenInt (apply8 roundEven v).1 ∧ evenInt (apply8 roundEven v).2.1 ∧
    evenInt (apply8 roundEven v).2.2.1 ∧
    evenInt (apply8 roundEven v).2.2.2.1 ∧
    evenInt (apply8 roundEven v).2.2.2.2.1 ∧
    evenInt (apply8 roundEven v).2.2.2.2.2.1 ∧
    evenInt (apply8 roundEven v).2.2.2.2.2.2.1 ∧
    evenInt (apply8 roundEven v).2.2.2.2.2.2.2 := by
  obtain ⟨a, b, c, d, e, f, g, h⟩ := v
  exact ⟨evenInt_roundEven a, evenInt_roundEven b, evenInt_roundEven c,
    evenInt_roundEven d, evenInt_roundEven e, evenInt_roundEven f,
    evenInt_roundEven g, evenInt_roundEven h⟩

theorem apply8_roundOdd_odd (v : Vec8) :
    oddInt (apply8 roundOdd v).1 ∧ oddInt (apply8 roundOdd v).2.1 ∧
    oddInt (apply8 roundOdd v).2.2.1 ∧
    oddInt (apply8 roundOdd v).2.2.2.1 ∧
    oddInt (apply8 roundOdd v).2.2.2.2.1 ∧
    oddInt (apply8 roundOdd v).2.2.2.2.2.1 ∧
    oddInt (apply8 roundOdd v).2.2.2.2.2.2.1 ∧
    oddInt (apply8 roundOdd v).2.2.2.2.2.2.2 := by
  obtain ⟨a, b, c, d, e, f, g, h⟩ := v
  exact ⟨oddInt_roundOdd a, oddInt_roundOdd b, oddInt_roundOdd c,
    oddInt_roundOdd d, oddInt_roundOdd e, oddInt_roundOdd f,
    oddInt_roundOdd g, oddInt_roundOdd h⟩

theorem sum8_adjustCoord (i : Nat) (δ : Int) (r : Vec8) (hi : i < 8) :
    sum8 (adjustCoord i δ r) = sum8 r + δ := by
  obtain ⟨a, b, c, d, e, f, g, h⟩ := r
  rcases i with _ | _ | _ | _ | _ | _ | _ | _ | i
  · simp [sum8, adjustCoord]; omega
  · simp [sum8, adjustCoord]; omega
  · simp [sum8, adjustCoord]; omega
  · simp [sum8, adjustCoord]; omega
  · simp [sum8, adjustCoord]; omega
  · simp [sum8, adjustCoord]; omega
  · simp [sum8, adjustCoord]; omega
  · simp [sum8, adjustCoord]; omega
  · omega


set_option maxRecDepth 8192 in
theorem snapEven_mem (v : Vec8) : inE8Scaled (snapEven v) := by
  have hev := apply8_roundEven_even v
  have h1 : (apply8 roundEven v).1 % 2 = 0 := hev.1
  have h2 : (apply8 roundEven v).2.1 % 2 = 0 := hev.2.1
  have h3 : (apply8 roundEven v).2.2.1 % 2 = 0 := hev.2.2.1
  have h4 : (apply8 roundEven v).2.2.2.1 % 2 = 0 := hev.2.2.2.1
  have h5 : (apply8 roundEven v).2.2.2.2.1 % 2 = 0 := hev.2.2.2.2.1
  have h6 : (apply8 roundEven v).2.2.2.2.2.1 % 2 = 0 := hev.2.2.2.2.2.1
  have h7 : (apply8 roundEven v).2.2.2.2.2.2.1 % 2 = 0 :=
    hev.2.2.2.2.2.2.1
  have h8 : (apply8 roundEven v).2.2.2.2.2.2.2 % 2 = 0 :=
    hev.2.2.2.2.2.2.2
  have hsumEven : sum8 (apply8 roundEven v) % 2 = 0 := by
    simp only [sum8]; omega
  unfold snapEven
  by_cases hpar : parityOkEven (apply8 roundEven v) = true
  · rw [ite_eq_left hpar]
    refine ⟨Or.inl ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩, ?_⟩
    · exact hev.1
    · exact hev.2.1
    · exact hev.2.2.1
    · exact hev.2.2.2.1
    · exact hev.2.2.2.2.1
    · exact hev.2.2.2.2.2.1
    · exact hev.2.2.2.2.2.2.1
    · exact hev.2.2.2.2.2.2.2
    · have hsum2 : (sum8 (apply8 roundEven v) / 2) % 2 = 0 := by
        have h := hpar
        unfold parityOkEven at h
        exact beq_iff_eq.mp h
      simp only [sum8] at hsum2 ⊢
      omega
  · rw [ite_eq_right hpar]
    have hmem := (argminDist_spec v (adjustCandidates (apply8 roundEven v))
      (adjustCoord 0 2 (apply8 roundEven v))).1
    have hcand : argminDist v (adjustCandidates (apply8 roundEven v))
        (adjustCoord 0 2 (apply8 roundEven v)) ∈
        adjustCandidates (apply8 roundEven v) := by
      rcases List.mem_cons.mp hmem with h0 | h1
      · rw [h0]; simp [adjustCandidates]
      · exact h1
    have hsum2 : (sum8 (apply8 roundEven v) / 2) % 2 = 1 := by
      have hne : (sum8 (apply8 roundEven v) / 2) % 2 ≠ 0 := by
        intro hc
        apply hpar
        simp [parityOkEven, hc]
      omega
    simp only [adjustCandidates, List.mem_cons, List.not_mem_nil,
      or_false] at hcand
    simp only [adjustCandidates] at ⊢
    rcases hcand with h0 | h0 | h0 | h0 | h0 | h0 | h0 | h0 |
      h0 | h0 | h0 | h0 | h0 | h0 | h0 | h0 <;> rw [h0] <;>
      refine ⟨Or.inl ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩, ?_⟩ <;>
      (try rw [sum8_adjustCoord _ _ _ (by omega)]) <;>
      (try simp only [adjustCoord, evenInt]) <;>
      omega

set_option maxRecDepth 8192 in
theorem snapOdd_mem (v : Vec8) : inE8Scaled (snapOdd v) := by
  have hev := apply8_roundOdd_odd v
  have h1 : (apply8 roundOdd v).1 % 2 = 1 := hev.1
  have h2 : (apply8 roundOdd v).2.1 % 2 = 1 := hev.2.1
  have h3 : (apply8 roundOdd v).2.2.1 % 2 = 1 := hev.2.2.1
  have h4 : (apply8 roundOdd v).2.2.2.1 % 2 = 1 := hev.2.2.2.1
  have h5 : (apply8 roundOdd v).2.2.2.2.1 % 2 = 1 := hev.2.2.2.2.1
  have h6 : (apply8 roundOdd v).2.2.2.2.2.1 % 2 = 1 := hev.2.2.2.2.2.1
  have h7 : (apply8 roundOdd v).2.2.2.2.2.2.1 % 2 = 1 :=
    hev.2.2.2.2.2.2.1
  have h8 : (apply8 roundOdd v).2.2.2.2.2.2.2 % 2 = 1 :=
    hev.2.2.2.2.2.2.2
  have hsumEven : sum8 (apply8 roundOdd v) % 2 = 0 := by
    simp only [sum8]; omega
  unfold snapOdd
  by_cases hpar : parityOkOdd (apply8 roundOdd v) = true
  · rw [ite_eq_left hpar]
    refine ⟨Or.inr ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩, ?_⟩
    · exact hev.1
    · exact hev.2.1
    · exact hev.2.2.1
    · exact hev.2.2.2.1
    · exact hev.2.2.2.2.1
    · exact hev.2.2.2.2.2.1
    · exact hev.2.2.2.2.2.2.1
    · exact hev.2.2.2.2.2.2.2
    · have hsum2 : ((sum8 (apply8 roundOdd v) - 8) / 2) % 2 = 0 := by
        have h := hpar
        unfold parityOkOdd at h
        exact beq_iff_eq.mp h
      simp only [sum8] at hsum2 ⊢
      omega
  · rw [ite_eq_right hpar]
    have hmem := (argminDist_spec v (adjustCandidates (apply8 roundOdd v))
      (adjustCoord 0 2 (apply8 roundOdd v))).1
    have hcand : argminDist v (adjustCandidates (apply8 roundOdd v))
        (adjustCoord 0 2 (apply8 roundOdd v)) ∈
        adjustCandidates (apply8 roundOdd v) := by
      rcases List.mem_cons.mp hmem with h0 | h1
      · rw [h0]; simp [adjustCandidates]
      · exact h1
    have hsum2 : ((sum8 (apply8 roundOdd v) - 8) / 2) % 2 = 1 := by
      have hne : ((sum8 (apply8 roundOdd v) - 8) / 2) % 2 ≠ 0 := by
        intro hc
        apply hpar
        simp [parityOkOdd, hc]
      omega
    simp only [adjustCandidates, List.mem_cons, List.not_mem_nil,
      or_false] at hcand
    simp only [adjustCandidates] at ⊢
    rcases hcand with h0 | h0 | h0 | h0 | h0 | h0 | h0 | h0 |
      h0 | h0 | h0 | h0 | h0 | h0 | h0 | h0 <;> rw [h0] <;>
      refine ⟨Or.inr ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩, ?_⟩ <;>
      (try rw [sum8_adjustCoord _ _ _ (by omega)]) <;>
      (try simp only [adjustCoord, oddInt]) <;>
      omega

theorem snap_mem (v : Vec8) : inE8Scaled (snap v) := by
  unfold snap
  by_cases hle : dist2 (snapEven v) v ≤ dist2 (snapOdd v) v
  · rw [ite_eq_left hle]; exact snapEven_mem v
  · rw [ite_eq_right hle]; exact snapOdd_mem v


theorem term_nonneg_even (e d : Int) (he : e = 0 ∨ e = -1)
    (hd : d % 2 = 0) : 0 ≤ d * d + d * e + d * e := by
  rcases he with rfl | rfl
  · have hnn := mul_self_nonneg d
    simp only [Int.mul_zero]
    omega
  · have heq : d * d + d * (-1) + d * (-1) = d * (d - 2) := by
      simp only [Int.mul_sub, Int.mul_neg, Int.mul_one]
      omega
    rw [heq]
    by_cases hsign : 0 ≤ d
    · have hd2 : d = 0 ∨ 2 ≤ d := by omega
      rcases hd2 with rfl | h2
      · simp
      · exact Int.mul_nonneg (by omega) (by omega)
    · exact Int.mul_nonneg_of_nonpos_of_nonpos (by omega) (by omega)

theorem term_nonneg_odd (e d : Int) (he : e = 0 ∨ e = 1)
    (hd : d % 2 = 0) : 0 ≤ d * d + d * e + d * e := by
  rcases he with rfl | rfl
  · have hnn := mul_self_nonneg d
    simp only [Int.mul_zero]
    omega
  · by_cases hsign : 0 ≤ d
    · have h1 := mul_self_nonneg d
      simp only [Int.mul_one]
      omega
    · have heq : d * d + d * 1 + d * 1 = d * (d + 2) := by
        simp only [Int.mul_add, Int.mul_one]
        omega
      rw [heq]
      exact Int.mul_nonneg_of_nonpos_of_nonpos (by omega) (by omega)

theorem four_le_mul_self_of_even_ne_zero (d : Int) (hd : d % 2 = 0)
    (hd0 : d ≠ 0) : 4 ≤ d * d := by
  by_cases hsign : 0 ≤ d
  · have h2 : (2 : Int) ≤ d := by omega
    calc (4 : Int) = 2 * 2 := by decide
      _ ≤ d * d := Int.mul_le_mul h2 h2 (by decide) (by omega)
  · have h2 : (2 : Int) ≤ -d := by omega
    have hle := Int.mul_le_mul h2 h2 (by decide) (by omega)
    have heq : (-d) * (-d) = d * d := by
      simp [Int.neg_mul, Int.mul_neg]
    omega

theorem term_ge_adjust_even (e d : Int) (he : e = 0 ∨ e = -1)
    (hd : d % 2 = 0) (hd0 : d ≠ 0) :
    (if 0 ≤ d then (2 + e) * (2 + e) - e * e
     else (-2 + e) * (-2 + e) - e * e) ≤ d * d + d * e + d * e := by
  have h4 : 4 ≤ d * d := four_le_mul_self_of_even_ne_zero d hd hd0
  rcases he with rfl | rfl
  · by_cases hsign : 0 ≤ d
    · rw [ite_eq_left hsign]
      simp only [Int.mul_zero]
      have hL : (2 + 0) * (2 + (0 : Int)) - 0 * (0 : Int) = 4 := by decide
      omega
    · rw [ite_eq_right hsign]
      simp only [Int.mul_zero]
      have hL : (-2 + 0) * (-2 + (0 : Int)) - 0 * (0 : Int) = 4 := by decide
      omega
  · by_cases hsign : 0 ≤ d
    · rw [ite_eq_left hsign]
      have hL : (2 + (-1)) * (2 + (-1)) - (-1) * (-1) = (0 : Int) := by
        decide
      rw [hL]
      exact term_nonneg_even (-1) d (Or.inr rfl) hd
    · rw [ite_eq_right hsign]
      have hL : (-2 + (-1)) * (-2 + (-1)) - (-1) * (-1) = (8 : Int) := by
        decide
      rw [hL]
      have hterm := term_nonneg_even (-1) d (Or.inr rfl) hd
      omega

theorem term_ge_adjust_odd (e d : Int) (he : e = 0 ∨ e = 1)
    (hd : d % 2 = 0) (hd0 : d ≠ 0) :
    (if 0 ≤ d then (2 + e) * (2 + e) - e * e
     else (-2 + e) * (-2 + e) - e * e) ≤ d * d + d * e + d * e := by
  have h4 : 4 ≤ d * d := four_le_mul_self_of_even_ne_zero d hd hd0
  rcases he with rfl | rfl
  · by_cases hsign : 0 ≤ d
    · rw [ite_eq_left hsign]
      simp only [Int.mul_zero]
      have hL : (2 + 0) * (2 + (0 : Int)) - 0 * (0 : Int) = 4 := by decide
      omega
    · rw [ite_eq_right hsign]
      simp only [Int.mul_zero]
      have hL : (-2 + 0) * (-2 + (0 : Int)) - 0 * (0 : Int) = 4 := by decide
      omega
  · by_cases hsign : 0 ≤ d
    · rw [ite_eq_left hsign]
      have hL : (2 + 1) * (2 + (1 : Int)) - 1 * (1 : Int) = (8 : Int) := by
        decide
      rw [hL]
      have hterm := term_nonneg_odd 1 d (Or.inr rfl) hd
      omega
    · rw [ite_eq_right hsign]
      have hL : (-2 + 1) * (-2 + (1 : Int)) - 1 * (1 : Int) = (0 : Int) := by
        decide
      rw [hL]
      exact term_nonneg_odd 1 d (Or.inr rfl) hd

theorem coordOf_sub8 (i : Nat) (a b : Vec8) (hi : i < 8) :
    coordOf i (sub8 a b) = coordOf i a - coordOf i b := by
  obtain ⟨a1, a2, a3, a4, a5, a6, a7, a8⟩ := a
  obtain ⟨b1, b2, b3, b4, b5, b6, b7, b8⟩ := b
  rcases i with _ | _ | _ | _ | _ | _ | _ | _ | i
  · rfl
  · rfl
  · rfl
  · rfl
  · rfl
  · rfl
  · rfl
  · rfl
  · omega

theorem coordOf_add8 (i : Nat) (a b : Vec8) (hi : i < 8) :
    coordOf i (add8 a b) = coordOf i a + coordOf i b := by
  obtain ⟨a1, a2, a3, a4, a5, a6, a7, a8⟩ := a
  obtain ⟨b1, b2, b3, b4, b5, b6, b7, b8⟩ := b
  rcases i with _ | _ | _ | _ | _ | _ | _ | _ | i
  · rfl
  · rfl
  · rfl
  · rfl
  · rfl
  · rfl
  · rfl
  · rfl
  · omega

theorem coordOf_apply8 (f : Int → Int) (i : Nat) (v : Vec8) (hi : i < 8) :
    coordOf i (apply8 f v) = f (coordOf i v) := by
  obtain ⟨a1, a2, a3, a4, a5, a6, a7, a8⟩ := v
  rcases i with _ | _ | _ | _ | _ | _ | _ | _ | i
  · rfl
  · rfl
  · rfl
  · rfl
  · rfl
  · rfl
  · rfl
  · rfl
  · omega

theorem sq_adjust (r v δ : Int) :
    (r + δ - v) * (r + δ - v) =
      (r - v) * (r - v) + ((δ + (r - v)) * (δ + (r - v)) -
        (r - v) * (r - v)) := by
  have hdecomp : r + δ - v = δ + (r - v) := by omega
  rw [hdecomp]
  simp only [Int.add_mul, Int.mul_add]
  omega

theorem dist2_adjustCoord (i : Nat) (δ : Int) (r v : Vec8) (hi : i < 8) :
    dist2 (adjustCoord i δ r) v =
      dist2 r v + ((δ + coordOf i (sub8 r v)) * (δ + coordOf i (sub8 r v)) -
        coordOf i (sub8 r v) * coordOf i (sub8 r v)) := by
  obtain ⟨a1, a2, a3, a4, a5, a6, a7, a8⟩ := r
  obtain ⟨b1, b2, b3, b4, b5, b6, b7, b8⟩ := v
  rcases i with _ | _ | _ | _ | _ | _ | _ | _ | i
  · simp only [dist2, adjustCoord, coordOf, sub8]
    rw [sq_adjust]
    omega
  · simp only [dist2, adjustCoord, coordOf, sub8]
    rw [sq_adjust]
    omega
  · simp only [dist2, adjustCoord, coordOf, sub8]
    rw [sq_adjust]
    omega
  · simp only [dist2, adjustCoord, coordOf, sub8]
    rw [sq_adjust]
    omega
  · simp only [dist2, adjustCoord, coordOf, sub8]
    rw [sq_adjust]
    omega
  · simp only [dist2, adjustCoord, coordOf, sub8]
    rw [sq_adjust]
    omega
  · simp only [dist2, adjustCoord, coordOf, sub8]
    rw [sq_adjust]
    omega
  · simp only [dist2, adjustCoord, coordOf, sub8]
    rw [sq_adjust]
    omega
  · omega

theorem sum8_sub8 (a b : Vec8) : sum8 (sub8 a b) = sum8 a - sum8 b := by
  obtain ⟨a1, a2, a3, a4, a5, a6, a7, a8⟩ := a
  obtain ⟨b1, b2, b3, b4, b5, b6, b7, b8⟩ := b
  simp only [sum8, sub8]
  omega

theorem sum8_add8 (a b : Vec8) : sum8 (add8 a b) = sum8 a + sum8 b := by
  obtain ⟨a1, a2, a3, a4, a5, a6, a7, a8⟩ := a
  obtain ⟨b1, b2, b3, b4, b5, b6, b7, b8⟩ := b
  simp only [sum8, add8]
  omega


theorem dist2_roundEven_le (v w : Vec8)
    (hw : evenInt w.1 ∧ evenInt w.2.1 ∧ evenInt w.2.2.1 ∧
      evenInt w.2.2.2.1 ∧ evenInt w.2.2.2.2.1 ∧
      evenInt w.2.2.2.2.2.1 ∧ evenInt w.2.2.2.2.2.2.1 ∧
      evenInt w.2.2.2.2.2.2.2) :
    dist2 (apply8 roundEven v) v ≤ dist2 w v := by
  obtain ⟨a, b, c, d, e, f, g, h⟩ := v
  obtain ⟨p, q, r, s, t, u, x, y⟩ := w
  obtain ⟨hw1, hw2, hw3, hw4, hw5, hw6, hw7, hw8⟩ := hw
  simp only [evenInt] at hw1 hw2 hw3 hw4 hw5 hw6 hw7 hw8
  have ht1 := term_nonneg_even (roundEven a - a) (p - roundEven a)
    (roundEven_sub a) (by
      have e1 : roundEven a % 2 = 0 := evenInt_roundEven a
      omega)
  have ht2 := term_nonneg_even (roundEven b - b) (q - roundEven b)
    (roundEven_sub b) (by
      have e1 : roundEven b % 2 = 0 := evenInt_roundEven b
      omega)
  have ht3 := term_nonneg_even (roundEven c - c) (r - roundEven c)
    (roundEven_sub c) (by
      have e1 : roundEven c % 2 = 0 := evenInt_roundEven c
      omega)
  have ht4 := term_nonneg_even (roundEven d - d) (s - roundEven d)
    (roundEven_sub d) (by
      have e1 : roundEven d % 2 = 0 := evenInt_roundEven d
      omega)
  have ht5 := term_nonneg_even (roundEven e - e) (t - roundEven e)
    (roundEven_sub e) (by
      have e1 : roundEven e % 2 = 0 := evenInt_roundEven e
      omega)
  have ht6 := term_nonneg_even (roundEven f - f) (u - roundEven f)
    (roundEven_sub f) (by
      have e1 : roundEven f % 2 = 0 := evenInt_roundEven f
      omega)
  have ht7 := term_nonneg_even (roundEven g - g) (x - roundEven g)
    (roundEven_sub g) (by
      have e1 : roundEven g % 2 = 0 := evenInt_roundEven g
      omega)
  have ht8 := term_nonneg_even (roundEven h - h) (y - roundEven h)
    (roundEven_sub h) (by
      have e1 : roundEven h % 2 = 0 := evenInt_roundEven h
      omega)
  have hx1 := sq_expand p (roundEven a) a
  have hx2 := sq_expand q (roundEven b) b
  have hx3 := sq_expand r (roundEven c) c
  have hx4 := sq_expand s (roundEven d) d
  have hx5 := sq_expand t (roundEven e) e
  have hx6 := sq_expand u (roundEven f) f
  have hx7 := sq_expand x (roundEven g) g
  have hx8 := sq_expand y (roundEven h) h
  simp only [dist2, apply8]
  omega

theorem dist2_roundOdd_le (v w : Vec8)
    (hw : oddInt w.1 ∧ oddInt w.2.1 ∧ oddInt w.2.2.1 ∧
      oddInt w.2.2.2.1 ∧ oddInt w.2.2.2.2.1 ∧
      oddInt w.2.2.2.2.2.1 ∧ oddInt w.2.2.2.2.2.2.1 ∧
      oddInt w.2.2.2.2.2.2.2) :
    dist2 (apply8 roundOdd v) v ≤ dist2 w v := by
  obtain ⟨a, b, c, d, e, f, g, h⟩ := v
  obtain ⟨p, q, r, s, t, u, x, y⟩ := w
  obtain ⟨hw1, hw2, hw3, hw4, hw5, hw6, hw7, hw8⟩ := hw
  simp only [oddInt] at hw1 hw2 hw3 hw4 hw5 hw6 hw7 hw8
  have ht1 := term_nonneg_odd (roundOdd a - a) (p - roundOdd a)
    (roundOdd_sub a) (by
      have e1 : roundOdd a % 2 = 1 := oddInt_roundOdd a
      omega)
  have ht2 := term_nonneg_odd (roundOdd b - b) (q - roundOdd b)
    (roundOdd_sub b) (by
      have e1 : roundOdd b % 2 = 1 := oddInt_roundOdd b
      omega)
  have ht3 := term_nonneg_odd (roundOdd c - c) (r - roundOdd c)
    (roundOdd_sub c) (by
      have e1 : roundOdd c % 2 = 1 := oddInt_roundOdd c
      omega)
  have ht4 := term_nonneg_odd (roundOdd d - d) (s - roundOdd d)
    (roundOdd_sub d) (by
      have e1 : roundOdd d % 2 = 1 := oddInt_roundOdd d
      omega)
  have ht5 := term_nonneg_odd (roundOdd e - e) (t - roundOdd e)
    (roundOdd_sub e) (by
      have e1 : roundOdd e % 2 = 1 := oddInt_roundOdd e
      omega)
  have ht6 := term_nonneg_odd (roundOdd f - f) (u - roundOdd f)
    (roundOdd_sub f) (by
      have e1 : roundOdd f % 2 = 1 := oddInt_roundOdd f
      omega)
  have ht7 := term_nonneg_odd (roundOdd g - g) (x - roundOdd g)
    (roundOdd_sub g) (by
      have e1 : roundOdd g % 2 = 1 := oddInt_roundOdd g
      omega)
  have ht8 := term_nonneg_odd (roundOdd h - h) (y - roundOdd h)
    (roundOdd_sub h) (by
      have e1 : roundOdd h % 2 = 1 := oddInt_roundOdd h
      omega)
  have hx1 := sq_expand p (roundOdd a) a
  have hx2 := sq_expand q (roundOdd b) b
  have hx3 := sq_expand r (roundOdd c) c
  have hx4 := sq_expand s (roundOdd d) d
  have hx5 := sq_expand t (roundOdd e) e
  have hx6 := sq_expand u (roundOdd f) f
  have hx7 := sq_expand x (roundOdd g) g
  have hx8 := sq_expand y (roundOdd h) h
  simp only [dist2, apply8]
  omega

set_option maxRecDepth 8192 in
theorem snapEven_optimal (v w : Vec8) (hw : inE8Scaled w)
    (hwev : evenInt w.1 ∧ evenInt w.2.1 ∧ evenInt w.2.2.1 ∧
      evenInt w.2.2.2.1 ∧ evenInt w.2.2.2.2.1 ∧
      evenInt w.2.2.2.2.2.1 ∧ evenInt w.2.2.2.2.2.2.1 ∧
      evenInt w.2.2.2.2.2.2.2) :
    dist2 (snapEven v) v ≤ dist2 w v := by
  have hev := apply8_roundEven_even v
  obtain ⟨g1, g2, g3, g4, g5, g6, g7, g8⟩ := hev
  simp only [evenInt] at g1 g2 g3 g4 g5 g6 g7 g8
  obtain ⟨gw1, gw2, gw3, gw4, gw5, gw6, gw7, gw8⟩ := hwev
  simp only [evenInt] at gw1 gw2 gw3 gw4 gw5 gw6 gw7 gw8
  unfold snapEven
  by_cases hpar : parityOkEven (apply8 roundEven v) = true
  · rw [ite_eq_left hpar]
    exact dist2_roundEven_le v w ⟨gw1, gw2, gw3, gw4, gw5, gw6, gw7, gw8⟩
  · rw [ite_eq_right hpar]
    have hle := (argminDist_spec v (adjustCandidates (apply8 roundEven v))
      (adjustCoord 0 2 (apply8 roundEven v))).2.2
    have hsumw : sum8 w % 4 = 0 := hw.2
    have hsumr2 : (sum8 (apply8 roundEven v) / 2) % 2 = 1 := by
      have hne : (sum8 (apply8 roundEven v) / 2) % 2 ≠ 0 := by
        intro hc
        apply hpar
        simp [parityOkEven, hc]
      simp only [sum8] at hne ⊢
      omega
    have hsumne : sum8 (sub8 w (apply8 roundEven v)) ≠ 0 := by
      rw [sum8_sub8]
      simp only [sum8] at hsumw hsumr2 ⊢
      omega
    obtain ⟨j, hj8, hjne⟩ := exists_coordOf_ne_zero _ hsumne
    have hdj : coordOf j (sub8 w (apply8 roundEven v)) % 2 = 0 := by
      rw [coordOf_sub8 _ _ _ hj8, coordOf_apply8 _ _ _ hj8]
      have hwj : coordOf j w % 2 = 0 := by
        obtain ⟨a1, a2, a3, a4, a5, a6, a7, a8⟩ := w
        rcases j with _ | _ | _ | _ | _ | _ | _ | _ | j
        · exact gw1
        · exact gw2
        · exact gw3
        · exact gw4
        · exact gw5
        · exact gw6
        · exact gw7
        · exact gw8
        · omega
      have hevj : roundEven (coordOf j v) % 2 = 0 :=
        evenInt_roundEven _
      omega
    have hej : coordOf j (sub8 (apply8 roundEven v) v) = 0 ∨
        coordOf j (sub8 (apply8 roundEven v) v) = -1 := by
      rw [coordOf_sub8 _ _ _ hj8, coordOf_apply8 _ _ _ hj8]
      exact roundEven_sub _
    have htermj := term_nonneg_even (coordOf j (sub8 (apply8 roundEven v) v))
      (coordOf j (sub8 w (apply8 roundEven v))) hej hdj
    have hadj := dist2_adjustCoord j
      (if 0 ≤ coordOf j (sub8 w (apply8 roundEven v)) then 2 else -2)
      (apply8 roundEven v) v hj8
    have hcand : adjustCoord j
        (if 0 ≤ coordOf j (sub8 w (apply8 roundEven v)) then 2 else -2)
        (apply8 roundEven v) ∈ adjustCandidates (apply8 roundEven v) := by
      by_cases hsign : 0 ≤ coordOf j (sub8 w (apply8 roundEven v))
      · rw [ite_eq_left hsign]
        rcases j with _ | _ | _ | _ | _ | _ | _ | _ | j
        · simp [adjustCandidates]
        · simp [adjustCandidates]
        · simp [adjustCandidates]
        · simp [adjustCandidates]
        · simp [adjustCandidates]
        · simp [adjustCandidates]
        · simp [adjustCandidates]
        · simp [adjustCandidates]
        · exact absurd hj8 (by omega)
      · rw [ite_eq_right hsign]
        rcases j with _ | _ | _ | _ | _ | _ | _ | _ | j
        · simp [adjustCandidates]
        · simp [adjustCandidates]
        · simp [adjustCandidates]
        · simp [adjustCandidates]
        · simp [adjustCandidates]
        · simp [adjustCandidates]
        · simp [adjustCandidates]
        · simp [adjustCandidates]
        · exact absurd hj8 (by omega)
    have hle1 := hle _ hcand
    have hge := term_ge_adjust_even (coordOf j (sub8 (apply8 roundEven v) v))
      (coordOf j (sub8 w (apply8 roundEven v))) hej hdj hjne
    have hsumineq : dist2 (apply8 roundEven v) v +
        (coordOf j (sub8 w (apply8 roundEven v)) *
          coordOf j (sub8 w (apply8 roundEven v)) +
        coordOf j (sub8 w (apply8 roundEven v)) *
          coordOf j (sub8 (apply8 roundEven v) v) +
        coordOf j (sub8 w (apply8 roundEven v)) *
          coordOf j (sub8 (apply8 roundEven v) v)) ≤ dist2 w v := by
      obtain ⟨a, b, c, d, e, f, g, h⟩ := v
      obtain ⟨p, q, r0, s, t, u, x, y⟩ := w
      have ht1 := term_nonneg_even (roundEven a - a) (p - roundEven a)
        (roundEven_sub a) (by
          have e1 : roundEven a % 2 = 0 := evenInt_roundEven a
          have e2 : p % 2 = 0 := gw1
          omega)
      have ht2 := term_nonneg_even (roundEven b - b) (q - roundEven b)
        (roundEven_sub b) (by
          have e1 : roundEven b % 2 = 0 := evenInt_roundEven b
          have e2 : q % 2 = 0 := gw2
          omega)
      have ht3 := term_nonneg_even (roundEven c - c) (r0 - roundEven c)
        (roundEven_sub c) (by
          have e1 : roundEven c % 2 = 0 := evenInt_roundEven c
          have e2 : r0 % 2 = 0 := gw3
          omega)
      have ht4 := term_nonneg_even (roundEven d - d) (s - roundEven d)
        (roundEven_sub d) (by
          have e1 : roundEven d % 2 = 0 := evenInt_roundEven d
          have e2 : s % 2 = 0 := gw4
          omega)
      have ht5 := term_nonneg_even (roundEven e - e) (t - roundEven e)
        (roundEven_sub e) (by
          have e1 : roundEven e % 2 = 0 := evenInt_roundEven e
          have e2 : t % 2 = 0 := gw5
          omega)
      have ht6 := term_nonneg_even (roundEven f - f) (u - roundEven f)
        (roundEven_sub f) (by
          have e1 : roundEven f % 2 = 0 := evenInt_roundEven f
          have e2 : u % 2 = 0 := gw6
          omega)
      have ht7 := term_nonneg_even (roundEven g - g) (x - roundEven g)
        (roundEven_sub g) (by
          have e1 : roundEven g % 2 = 0 := evenInt_roundEven g
          have e2 : x % 2 = 0 := gw7
          omega)
      have ht8 := term_nonneg_even (roundEven h - h) (y - roundEven h)
        (roundEven_sub h) (by
          have e1 : roundEven h % 2 = 0 := evenInt_roundEven h
          have e2 : y % 2 = 0 := gw8
          omega)
      have hx1 := sq_expand p (roundEven a) a
      have hx2 := sq_expand q (roundEven b) b
      have hx3 := sq_expand r0 (roundEven c) c
      have hx4 := sq_expand s (roundEven d) d
      have hx5 := sq_expand t (roundEven e) e
      have hx6 := sq_expand u (roundEven f) f
      have hx7 := sq_expand x (roundEven g) g
      have hx8 := sq_expand y (roundEven h) h
      rcases j with _ | _ | _ | _ | _ | _ | _ | _ | j
      · simp only [coordOf, sub8, apply8, dist2] at htermj ⊢
        omega
      · simp only [coordOf, sub8, apply8, dist2] at htermj ⊢
        omega
      · simp only [coordOf, sub8, apply8, dist2] at htermj ⊢
        omega
      · simp only [coordOf, sub8, apply8, dist2] at htermj ⊢
        omega
      · simp only [coordOf, sub8, apply8, dist2] at htermj ⊢
        omega
      · simp only [coordOf, sub8, apply8, dist2] at htermj ⊢
        omega
      · simp only [coordOf, sub8, apply8, dist2] at htermj ⊢
        omega
      · simp only [coordOf, sub8, apply8, dist2] at htermj ⊢
        omega
      · exact absurd hj8 (by omega)
    by_cases hsign : 0 ≤ coordOf j (sub8 w (apply8 roundEven v)) <;>
      simp only [hsign, ite_true, ite_false] at hadj hge hle1 ⊢ <;>
      omega

set_option maxRecDepth 8192 in
theorem snapOdd_optimal (v w : Vec8) (hw : inE8Scaled w)
    (hodd : oddInt w.1 ∧ oddInt w.2.1 ∧ oddInt w.2.2.1 ∧
      oddInt w.2.2.2.1 ∧ oddInt w.2.2.2.2.1 ∧
      oddInt w.2.2.2.2.2.1 ∧ oddInt w.2.2.2.2.2.2.1 ∧
      oddInt w.2.2.2.2.2.2.2) :
    dist2 (snapOdd v) v ≤ dist2 w v := by
  have hev := apply8_roundOdd_odd v
  obtain ⟨g1, g2, g3, g4, g5, g6, g7, g8⟩ := hev
  simp only [oddInt] at g1 g2 g3 g4 g5 g6 g7 g8
  obtain ⟨gw1, gw2, gw3, gw4, gw5, gw6, gw7, gw8⟩ := hodd
  simp only [oddInt] at gw1 gw2 gw3 gw4 gw5 gw6 gw7 gw8
  unfold snapOdd
  by_cases hpar : parityOkOdd (apply8 roundOdd v) = true
  · rw [ite_eq_left hpar]
    exact dist2_roundOdd_le v w ⟨gw1, gw2, gw3, gw4, gw5, gw6, gw7, gw8⟩
  · rw [ite_eq_right hpar]
    have hle := (argminDist_spec v (adjustCandidates (apply8 roundOdd v))
      (adjustCoord 0 2 (apply8 roundOdd v))).2.2
    have hsumw : sum8 w % 4 = 0 := hw.2
    have hsumr2 : ((sum8 (apply8 roundOdd v) - 8) / 2) % 2 = 1 := by
      have hne : ((sum8 (apply8 roundOdd v) - 8) / 2) % 2 ≠ 0 := by
        intro hc
        apply hpar
        simp [parityOkOdd, hc]
      simp only [sum8] at hne ⊢
      omega
    have hsumne : sum8 (sub8 w (apply8 roundOdd v)) ≠ 0 := by
      rw [sum8_sub8]
      simp only [sum8] at hsumw hsumr2 ⊢
      omega
    obtain ⟨j, hj8, hjne⟩ := exists_coordOf_ne_zero _ hsumne
    have hdj : coordOf j (sub8 w (apply8 roundOdd v)) % 2 = 0 := by
      rw [coordOf_sub8 _ _ _ hj8, coordOf_apply8 _ _ _ hj8]
      have hwj : coordOf j w % 2 = 1 := by
        obtain ⟨a1, a2, a3, a4, a5, a6, a7, a8⟩ := w
        rcases j with _ | _ | _ | _ | _ | _ | _ | _ | j
        · exact gw1
        · exact gw2
        · exact gw3
        · exact gw4
        · exact gw5
        · exact gw6
        · exact gw7
        · exact gw8
        · omega
      have hevj : roundOdd (coordOf j v) % 2 = 1 :=
        oddInt_roundOdd _
      omega
    have hej : coordOf j (sub8 (apply8 roundOdd v) v) = 0 ∨
        coordOf j (sub8 (apply8 roundOdd v) v) = 1 := by
      rw [coordOf_sub8 _ _ _ hj8, coordOf_apply8 _ _ _ hj8]
      exact roundOdd_sub _
    have htermj := term_nonneg_odd (coordOf j (sub8 (apply8 roundOdd v) v))
      (coordOf j (sub8 w (apply8 roundOdd v))) hej hdj
    have hadj := dist2_adjustCoord j
      (if 0 ≤ coordOf j (sub8 w (apply8 roundOdd v)) then 2 else -2)
      (apply8 roundOdd v) v hj8
    have hcand : adjustCoord j
        (if 0 ≤ coordOf j (sub8 w (apply8 roundOdd v)) then 2 else -2)
        (apply8 roundOdd v) ∈ adjustCandidates (apply8 roundOdd v) := by
      by_cases hsign : 0 ≤ coordOf j (sub8 w (apply8 roundOdd v))
      · rw [ite_eq_left hsign]
        rcases j with _ | _ | _ | _ | _ | _ | _ | _ | j
        · simp [adjustCandidates]
        · simp [adjustCandidates]
        · simp [adjustCandidates]
        · simp [adjustCandidates]
        · simp [adjustCandidates]
        · simp [adjustCandidates]
        · simp [adjustCandidates]
        · simp [adjustCandidates]
        · exact absurd hj8 (by omega)
      · rw [ite_eq_right hsign]
        rcases j with _ | _ | _ | _ | _ | _ | _ | _ | j
        · simp [adjustCandidates]
        · simp [adjustCandidates]
        · simp [adjustCandidates]
        · simp [adjustCandidates]
        · simp [adjustCandidates]
        · simp [adjustCandidates]
        · simp [adjustCandidates]
        · simp [adjustCandidates]
        · exact absurd hj8 (by omega)
    have hle1 := hle _ hcand
    have hge := term_ge_adjust_odd (coordOf j (sub8 (apply8 roundOdd v) v))
      (coordOf j (sub8 w (apply8 roundOdd v))) hej hdj hjne
    have hsumineq : dist2 (apply8 roundOdd v) v +
        (coordOf j (sub8 w (apply8 roundOdd v)) *
          coordOf j (sub8 w (apply8 roundOdd v)) +
        coordOf j (sub8 w (apply8 roundOdd v)) *
          coordOf j (sub8 (apply8 roundOdd v) v) +
        coordOf j (sub8 w (apply8 roundOdd v)) *
          coordOf j (sub8 (apply8 roundOdd v) v)) ≤ dist2 w v := by
      obtain ⟨a, b, c, d, e, f, g, h⟩ := v
      obtain ⟨p, q, r0, s, t, u, x, y⟩ := w
      have ht1 := term_nonneg_odd (roundOdd a - a) (p - roundOdd a)
        (roundOdd_sub a) (by
          have e1 : roundOdd a % 2 = 1 := oddInt_roundOdd a
          have e2 : p % 2 = 1 := gw1
          omega)
      have ht2 := term_nonneg_odd (roundOdd b - b) (q - roundOdd b)
        (roundOdd_sub b) (by
          have e1 : roundOdd b % 2 = 1 := oddInt_roundOdd b
          have e2 : q % 2 = 1 := gw2
          omega)
      have ht3 := term_nonneg_odd (roundOdd c - c) (r0 - roundOdd c)
        (roundOdd_sub c) (by
          have e1 : roundOdd c % 2 = 1 := oddInt_roundOdd c
          have e2 : r0 % 2 = 1 := gw3
          omega)
      have ht4 := term_nonneg_odd (roundOdd d - d) (s - roundOdd d)
        (roundOdd_sub d) (by
          have e1 : roundOdd d % 2 = 1 := oddInt_roundOdd d
          have e2 : s % 2 = 1 := gw4
          omega)
      have ht5 := term_nonneg_odd (roundOdd e - e) (t - roundOdd e)
        (roundOdd_sub e) (by
          have e1 : roundOdd e % 2 = 1 := oddInt_roundOdd e
          have e2 : t % 2 = 1 := gw5
          omega)
      have ht6 := term_nonneg_odd (roundOdd f - f) (u - roundOdd f)
        (roundOdd_sub f) (by
          have e1 : roundOdd f % 2 = 1 := oddInt_roundOdd f
          have e2 : u % 2 = 1 := gw6
          omega)
      have ht7 := term_nonneg_odd (roundOdd g - g) (x - roundOdd g)
        (roundOdd_sub g) (by
          have e1 : roundOdd g % 2 = 1 := oddInt_roundOdd g
          have e2 : x % 2 = 1 := gw7
          omega)
      have ht8 := term_nonneg_odd (roundOdd h - h) (y - roundOdd h)
        (roundOdd_sub h) (by
          have e1 : roundOdd h % 2 = 1 := oddInt_roundOdd h
          have e2 : y % 2 = 1 := gw8
          omega)
      have hx1 := sq_expand p (roundOdd a) a
      have hx2 := sq_expand q (roundOdd b) b
      have hx3 := sq_expand r0 (roundOdd c) c
      have hx4 := sq_expand s (roundOdd d) d
      have hx5 := sq_expand t (roundOdd e) e
      have hx6 := sq_expand u (roundOdd f) f
      have hx7 := sq_expand x (roundOdd g) g
      have hx8 := sq_expand y (roundOdd h) h
      rcases j with _ | _ | _ | _ | _ | _ | _ | _ | j
      · simp only [coordOf, sub8, apply8, dist2] at htermj ⊢
        omega
      · simp only [coordOf, sub8, apply8, dist2] at htermj ⊢
        omega
      · simp only [coordOf, sub8, apply8, dist2] at htermj ⊢
        omega
      · simp only [coordOf, sub8, apply8, dist2] at htermj ⊢
        omega
      · simp only [coordOf, sub8, apply8, dist2] at htermj ⊢
        omega
      · simp only [coordOf, sub8, apply8, dist2] at htermj ⊢
        omega
      · simp only [coordOf, sub8, apply8, dist2] at htermj ⊢
        omega
      · simp only [coordOf, sub8, apply8, dist2] at htermj ⊢
        omega
      · exact absurd hj8 (by omega)
    by_cases hsign : 0 ≤ coordOf j (sub8 w (apply8 roundOdd v)) <;>
      simp only [hsign, ite_true, ite_false] at hadj hge hle1 ⊢ <;>
      omega


theorem snap_optimal (v w : Vec8) (hw : inE8Scaled w) :
    dist2 (snap v) v ≤ dist2 w v := by
  have hcoset := hw.1
  unfold snap
  by_cases hle : dist2 (snapEven v) v ≤ dist2 (snapOdd v) v
  · rw [ite_eq_left hle]
    rcases hcoset with hev | hod
    · exact snapEven_optimal v w hw hev
    · have h1 := snapOdd_optimal v w hw hod
      omega
  · rw [ite_eq_right hle]
    rcases hcoset with hev | hod
    · have h1 := snapEven_optimal v w hw hev
      omega
    · exact snapOdd_optimal v w hw hod

/-- Dual-coset cliff margin: the difference of the squared
    distances to the two coset snaps. -/
def cosetMargin (v : Vec8) : Int :=
  dist2 (snapEven v) v - dist2 (snapOdd v) v

/-- The margin is zero iff the input is equidistant from the two
    cosets (the cliff edge). -/
theorem cosetMargin_eq_zero_iff (v : Vec8) :
    cosetMargin v = 0 ↔
      dist2 (snapEven v) v = dist2 (snapOdd v) v := by
  unfold cosetMargin
  constructor <;> intro h <;> omega

theorem cosetMargin_abs_eq_zero_iff (v : Vec8) :
    Int.natAbs (cosetMargin v) = 0 ↔
      dist2 (snapEven v) v = dist2 (snapOdd v) v := by
  unfold cosetMargin
  constructor <;> intro h <;> omega

/-- The snap always attains the closer coset's distance. -/
theorem snap_dist_le_both (v : Vec8) :
    dist2 (snap v) v ≤ dist2 (snapEven v) v ∧
      dist2 (snap v) v ≤ dist2 (snapOdd v) v := by
  unfold snap
  by_cases hle : dist2 (snapEven v) v ≤ dist2 (snapOdd v) v
  · rw [ite_eq_left hle]
    exact ⟨by omega, hle⟩
  · rw [ite_eq_right hle]
    exact ⟨by omega, by omega⟩

theorem add8_mem (a b : Vec8) (ha : inE8Scaled a) (hb : inE8Scaled b) :
    inE8Scaled (add8 a b) := by
  obtain ⟨a1, a2, a3, a4, a5, a6, a7, a8⟩ := a
  obtain ⟨b1, b2, b3, b4, b5, b6, b7, b8⟩ := b
  obtain ⟨hac, hasum⟩ := ha
  obtain ⟨hbc, hbsum⟩ := hb
  simp only [evenInt, oddInt, sum8] at hac hbc hasum hbsum
  refine ⟨?_, by simp only [sum8, add8]; omega⟩
  rcases hac with hcase | hcase <;> rcases hbc with hcase2 | hcase2 <;>
    obtain ⟨x1, x2, x3, x4, x5, x6, x7, x8⟩ := hcase <;>
    obtain ⟨y1, y2, y3, y4, y5, y6, y7, y8⟩ := hcase2 <;>
    first
    | (refine Or.inl ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩ <;>
        simp only [add8, evenInt] <;> omega)
    | (refine Or.inr ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩ <;>
        simp only [add8, oddInt] <;> omega)

/-- Two-stage residual snap: snap, then snap the residual and add. -/
def snap2 (v : Vec8) : Vec8 :=
  add8 (snap v) (snap (sub8 v (snap v)))

theorem snap2_mem (v : Vec8) : inE8Scaled (snap2 v) :=
  add8_mem _ _ (snap_mem v) (snap_mem _)

theorem dist2_snap2 (v : Vec8) :
    dist2 (snap2 v) v =
      dist2 (snap (sub8 v (snap v))) (sub8 v (snap v)) := by
  generalize hsnap : snap v = sr
  obtain ⟨a1, a2, a3, a4, a5, a6, a7, a8⟩ := v
  obtain ⟨b1, b2, b3, b4, b5, b6, b7, b8⟩ := sr
  have hcoord : ∀ x y z : Int,
      (y + x - z) * (y + x - z) = (x - (z - y)) * (x - (z - y)) := by
    intro x y z
    have h : y + x - z = x - (z - y) := by omega
    rw [h]
  unfold snap2
  rw [hsnap]
  simp only [dist2, add8, sub8, hcoord]

theorem dist2_zero_sub8 (v : Vec8) :
    dist2 (0, 0, 0, 0, 0, 0, 0, 0) (sub8 v (snap v)) =
      dist2 (snap v) v := by
  obtain ⟨a1, a2, a3, a4, a5, a6, a7, a8⟩ := v
  generalize hsnap : snap (a1, a2, a3, a4, a5, a6, a7, a8) = sr
  obtain ⟨b1, b2, b3, b4, b5, b6, b7, b8⟩ := sr
  have hneg : ∀ x y : Int,
      (0 - (x - y)) * (0 - (x - y)) = (y - x) * (y - x) := by
    intro x y
    have h : (0 : Int) - (x - y) = y - x := by omega
    rw [h]
  simp only [dist2, sub8, ← hsnap, hneg]

/-- Residual refinement is monotone: the two-stage snap never
    increases squared quantization error. -/
theorem snap2_mono (v : Vec8) : dist2 (snap2 v) v ≤ dist2 (snap v) v := by
  rw [dist2_snap2]
  have hzero : inE8Scaled (0, 0, 0, 0, 0, 0, 0, 0) := by
    refine ⟨Or.inl ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩, ?_⟩ <;>
      simp [evenInt, sum8]
  have hopt := snap_optimal (sub8 v (snap v)) (0, 0, 0, 0, 0, 0, 0, 0) hzero
  have h0 := dist2_zero_sub8 v
  omega


/-- The scaled E8 point (±1 coordinates) from a Hamming codeword:
    bit `i` set ↦ `+1`, clear ↦ `-1`. -/
def codewordBit (cw : UInt8) (i : Nat) : Int :=
  if cw.toNat.testBit i then 1 else -1

def codewordPoint (cw : UInt8) : Vec8 :=
  (codewordBit cw 0, codewordBit cw 1, codewordBit cw 2,
   codewordBit cw 3, codewordBit cw 4, codewordBit cw 5,
   codewordBit cw 6, codewordBit cw 7)

/-- E8P symmetry decoding: flip the sign of coordinate `i` when
    bit `i` of `mask` is set. -/
def e8pDecodeVec (cw : UInt8) (mask : Nat) : Vec8 :=
  (if mask.testBit 0 then -(codewordBit cw 0) else codewordBit cw 0,
   if mask.testBit 1 then -(codewordBit cw 1) else codewordBit cw 1,
   if mask.testBit 2 then -(codewordBit cw 2) else codewordBit cw 2,
   if mask.testBit 3 then -(codewordBit cw 3) else codewordBit cw 3,
   if mask.testBit 4 then -(codewordBit cw 4) else codewordBit cw 4,
   if mask.testBit 5 then -(codewordBit cw 5) else codewordBit cw 5,
   if mask.testBit 6 then -(codewordBit cw 6) else codewordBit cw 6,
   if mask.testBit 7 then -(codewordBit cw 7) else codewordBit cw 7)

instance decidableInE8Scaled (v : Vec8) : Decidable (inE8Scaled v) := by
  unfold inE8Scaled evenInt oddInt
  infer_instance

set_option maxRecDepth 8192 in
/-- Every Hamming codeword gives a scaled E8 point. -/
theorem codewordPoint_mem :
    ∀ cw ∈ hammingCodewords, inE8Scaled (codewordPoint cw) := by
  intro cw hc
  simp only [hammingCodewords, List.mem_cons, List.mem_singleton,
    List.not_mem_nil, or_false] at hc
  rcases hc with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl |
    rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl <;>
    simp only [inE8Scaled, codewordPoint, codewordBit, evenInt, oddInt,
      sum8] <;>
    decide

set_option maxRecDepth 8192 in
/-- E8P decoding with an even-weight sign mask stays inside the
    scaled E8 lattice. -/
theorem e8pDecodeVec_mem :
    ∀ cw ∈ hammingCodewords, ∀ mask ∈ List.range 256,
      ((List.range 8).filter (fun i => mask.testBit i)).length % 2 = 0 →
      inE8Scaled (e8pDecodeVec cw mask) := by
  intro cw hc mask _ hev
  have hodd : ∀ i, codewordBit cw i % 2 = 1 := by
    intro i
    unfold codewordBit
    by_cases h : cw.toNat.testBit i = true <;> simp [h]
  have hflip : ∀ (x : Int) (b : Bool),
      (if b then -x else x) = x - 2 * (if b then x else 0) := by
    intro x b
    cases b <;> simp <;> omega
  have hF : ((if mask.testBit 0 then codewordBit cw 0 else 0) +
      (if mask.testBit 1 then codewordBit cw 1 else 0) +
      (if mask.testBit 2 then codewordBit cw 2 else 0) +
      (if mask.testBit 3 then codewordBit cw 3 else 0) +
      (if mask.testBit 4 then codewordBit cw 4 else 0) +
      (if mask.testBit 5 then codewordBit cw 5 else 0) +
      (if mask.testBit 6 then codewordBit cw 6 else 0) +
      (if mask.testBit 7 then codewordBit cw 7 else 0)) % 2 = 0 := by
    have h0 := hodd 0
    have h1 := hodd 1
    have h2 := hodd 2
    have h3 := hodd 3
    have h4 := hodd 4
    have h5 := hodd 5
    have h6 := hodd 6
    have h7 := hodd 7
    by_cases hb0 : mask.testBit 0 = true <;>
    by_cases hb1 : mask.testBit 1 = true <;>
    by_cases hb2 : mask.testBit 2 = true <;>
    by_cases hb3 : mask.testBit 3 = true <;>
    by_cases hb4 : mask.testBit 4 = true <;>
    by_cases hb5 : mask.testBit 5 = true <;>
    by_cases hb6 : mask.testBit 6 = true <;>
    by_cases hb7 : mask.testBit 7 = true <;>
    simp [hb0, hb1, hb2, hb3, hb4, hb5, hb6, hb7, List.range_succ] at hev ⊢ <;>
    omega
  have hsum : sum8 (e8pDecodeVec cw mask) =
      sum8 (codewordPoint cw) -
        2 * ((if mask.testBit 0 then codewordBit cw 0 else 0) +
          (if mask.testBit 1 then codewordBit cw 1 else 0) +
          (if mask.testBit 2 then codewordBit cw 2 else 0) +
          (if mask.testBit 3 then codewordBit cw 3 else 0) +
          (if mask.testBit 4 then codewordBit cw 4 else 0) +
          (if mask.testBit 5 then codewordBit cw 5 else 0) +
          (if mask.testBit 6 then codewordBit cw 6 else 0) +
          (if mask.testBit 7 then codewordBit cw 7 else 0)) := by
    simp only [sum8, e8pDecodeVec, codewordPoint, hflip]
    omega
  have hcw := codewordPoint_mem cw hc
  refine ⟨Or.inr ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩, ?_⟩
  · show oddInt (if mask.testBit 0 then -(codewordBit cw 0)
      else codewordBit cw 0)
    have hb := hodd 0
    by_cases h : mask.testBit 0 = true <;> simp [h, oddInt] <;>
      omega
  · show oddInt (if mask.testBit 1 then -(codewordBit cw 1)
      else codewordBit cw 1)
    have hb := hodd 1
    by_cases h : mask.testBit 1 = true <;> simp [h, oddInt] <;>
      omega
  · show oddInt (if mask.testBit 2 then -(codewordBit cw 2)
      else codewordBit cw 2)
    have hb := hodd 2
    by_cases h : mask.testBit 2 = true <;> simp [h, oddInt] <;>
      omega
  · show oddInt (if mask.testBit 3 then -(codewordBit cw 3)
      else codewordBit cw 3)
    have hb := hodd 3
    by_cases h : mask.testBit 3 = true <;> simp [h, oddInt] <;>
      omega
  · show oddInt (if mask.testBit 4 then -(codewordBit cw 4)
      else codewordBit cw 4)
    have hb := hodd 4
    by_cases h : mask.testBit 4 = true <;> simp [h, oddInt] <;>
      omega
  · show oddInt (if mask.testBit 5 then -(codewordBit cw 5)
      else codewordBit cw 5)
    have hb := hodd 5
    by_cases h : mask.testBit 5 = true <;> simp [h, oddInt] <;>
      omega
  · show oddInt (if mask.testBit 6 then -(codewordBit cw 6)
      else codewordBit cw 6)
    have hb := hodd 6
    by_cases h : mask.testBit 6 = true <;> simp [h, oddInt] <;>
      omega
  · show oddInt (if mask.testBit 7 then -(codewordBit cw 7)
      else codewordBit cw 7)
    have hb := hodd 7
    by_cases h : mask.testBit 7 = true <;> simp [h, oddInt] <;>
      omega
  · rw [hsum]
    have hcw2 : sum8 (codewordPoint cw) % 4 = 0 := hcw.2
    omega

theorem e8pDecodeVec_zero_mask (cw : UInt8) :
    e8pDecodeVec cw 0 = codewordPoint cw := by
  simp [e8pDecodeVec, codewordPoint, codewordBit]

/-! Morton (Z-order) bit interleaving in 64-bit vectors. -/

/-- Spread the low `fuel` bits of `x` to positions `0,3,…`. -/
def spreadAux : Nat → BitVec 64 → BitVec 64
  | 0, _ => 0
  | fuel + 1, x =>
      spreadAux fuel x ||| (((x >>> fuel) &&& (1 : BitVec 64)) <<< (3 * fuel))

/-- Spread the low 21 bits of `x` to bit positions `0,3,…,60`. -/
def spreadBV (x : BitVec 64) : BitVec 64 := spreadAux 21 x

/-- Compact the low `fuel` bit triples at offset `bit`. -/
def compactAux (bit : Nat) : Nat → BitVec 64 → BitVec 64
  | 0, _ => 0
  | fuel + 1, m =>
      compactAux bit fuel m |||
        (((m >>> (3 * fuel + bit)) &&& (1 : BitVec 64)) <<< fuel)

/-- Compact bits at positions `bit, bit+3, …` down to `0..20`. -/
def compactBV (bit : Nat) (m : BitVec 64) : BitVec 64 :=
  compactAux bit 21 m

/-- Morton encode (masking inputs to 21 bits). -/
def mortonEncode (x y z : BitVec 64) : BitVec 64 :=
  spreadBV (x &&& 0x1FFFFF) ||| (spreadBV (y &&& 0x1FFFFF) <<< 1) |||
    (spreadBV (z &&& 0x1FFFFF) <<< 2)

/-- Morton decode. -/
def mortonDecode (m : BitVec 64) : BitVec 64 × BitVec 64 × BitVec 64 :=
  (compactBV 0 m, compactBV 1 m, compactBV 2 m)

theorem getLsbD_shiftRight' (x : BitVec 64) (n i : Nat) :
    (x >>> n).getLsbD i = x.getLsbD (i + n) := by
  simp only [BitVec.getLsbD, BitVec.toNat_ushiftRight,
    Nat.testBit_shiftRight, Nat.add_comm]

theorem getLsbD_one (j : Nat) :
    (1 : BitVec 64).getLsbD j = decide (j = 0) := by
  cases j with
  | zero => decide
  | succ j =>
      have hlt : (1 : Nat) < 2 ^ (j + 1) := by
        have h2 : (2 : Nat) ≤ 2 ^ (j + 1) :=
          Nat.pow_le_pow_right (show (0 : Nat) < 2 by decide) (show (1 : Nat) ≤ j + 1 by omega)
        omega
      simp [BitVec.getLsbD, Nat.testBit, Nat.shiftRight_eq_div_pow,
        Nat.div_eq_of_lt hlt]

theorem spreadAux_getLsbD : ∀ (fuel : Nat) (x : BitVec 64) (i : Nat),
    i < 64 →
    (spreadAux fuel x).getLsbD i =
      (decide (i % 3 = 0) && decide (i / 3 < fuel) &&
        x.getLsbD (i / 3)) := by
  intro fuel
  induction fuel with
  | zero =>
      intro x i _
      simp [spreadAux, BitVec.getLsbD, Nat.testBit]
  | succ fuel ih =>
      intro x i hi
      have h1eq : spreadAux (fuel + 1) x =
          spreadAux fuel x |||
            (((x >>> fuel) &&& (1 : BitVec 64)) <<< (3 * fuel)) := rfl
      rw [h1eq, BitVec.getLsbD_or, ih x i hi, BitVec.getLsbD_shiftLeft,
        BitVec.getLsbD_and, getLsbD_shiftRight', getLsbD_one]
      by_cases h3 : i % 3 = 0
      · by_cases hlt : i / 3 < fuel
        · have hlt' : i / 3 < fuel + 1 := by omega
          have hlt3 : i < 3 * fuel := by omega
          simp [h3, hlt, hlt', hi, hlt3]
        · by_cases heq : i = 3 * fuel
          · have hdiv : i / 3 = fuel := by omega
            have hsub : i - 3 * fuel = 0 := by omega
            simp [h3, hlt, hdiv, heq, hsub, hi] <;> omega
          · have hgt : 3 * fuel < i := by omega
            have hdiv : ¬ i / 3 < fuel + 1 := by omega
            have hsub : i - 3 * fuel ≠ 0 := by omega
            simp [h3, hlt, hdiv, hi, hgt, hsub]
      · have hne : i ≠ 3 * fuel := by omega
        by_cases hlt3 : i < 3 * fuel
        · simp [h3, hi, hne, hlt3]
        · have hsub2 : i - 3 * fuel ≠ 0 := by omega
          simp [h3, hi, hne, hlt3, hsub2]

theorem compactAux_getLsbD : ∀ (bit fuel : Nat) (m : BitVec 64)
    (i : Nat), i < 64 →
    (compactAux bit fuel m).getLsbD i =
      (decide (i < fuel) && m.getLsbD (3 * i + bit)) := by
  intro bit fuel
  induction fuel with
  | zero =>
      intro m i _
      simp [compactAux, BitVec.getLsbD, Nat.testBit]
  | succ fuel ih =>
      intro m i hi
      have h1eq : compactAux bit (fuel + 1) m =
          compactAux bit fuel m |||
            (((m >>> (3 * fuel + bit)) &&& (1 : BitVec 64)) <<< fuel) := rfl
      rw [h1eq, BitVec.getLsbD_or, ih m i hi, BitVec.getLsbD_shiftLeft,
        BitVec.getLsbD_and, getLsbD_shiftRight', getLsbD_one]
      by_cases hlt : i < fuel
      · have hlt' : i < fuel + 1 := by omega
        have hne : i ≠ fuel := by omega
        simp [hi, hlt, hlt', hne]
      · by_cases heq : i = fuel
        · have hsub : i - fuel = 0 := by omega
          have hidx : i - fuel + (3 * fuel + bit) = 3 * i + bit := by omega
          simp [hi, hlt, hsub, hidx, heq] <;> omega
        · have hsub : i - fuel ≠ 0 := by omega
          have hnot : ¬ i < fuel + 1 := by omega
          simp [hi, hlt, hsub, hnot]

theorem morton_decode_encode (x y z : BitVec 64) :
    mortonDecode (mortonEncode x y z) =
      (x &&& 0x1FFFFF, y &&& 0x1FFFFF, z &&& 0x1FFFFF) := by
  have hmask : (0x1FFFFF : BitVec 64).toNat = 2 ^ 21 - 1 := by decide
  have h0 : compactBV 0 (mortonEncode x y z) = x &&& 0x1FFFFF := by
    apply BitVec.eq_of_getLsbD_eq
    intro i hi
    show (compactAux 0 21 (mortonEncode x y z)).getLsbD i = _
    rw [compactAux_getLsbD 0 21 _ i hi]
    by_cases hi21 : i < 21
    · by_cases hi0 : i = 0
      · subst hi0
        simp only [mortonEncode, BitVec.getLsbD_or,
          BitVec.getLsbD_shiftLeft, spreadBV, BitVec.getLsbD_and, Nat.add_zero]
        rw [spreadAux_getLsbD 21 _ 0 (by omega),
          spreadAux_getLsbD 21 _ 0 (by omega),
          spreadAux_getLsbD 21 _ 0 (by omega)]
        simp [BitVec.getLsbD, hmask, Nat.testBit_two_pow_sub_one]
      · have e1 : (3 * i) % 3 = 0 := by omega
        have e2 : (3 * i) / 3 = i := by omega
        have e3 : (3 * i - 1) % 3 ≠ 0 := by omega
        have e4 : (3 * i - 2) % 3 ≠ 0 := by omega
        simp only [mortonEncode, BitVec.getLsbD_or,
          BitVec.getLsbD_shiftLeft, spreadBV, BitVec.getLsbD_and, Nat.add_zero]
        rw [spreadAux_getLsbD 21 _ (3 * i) (by omega),
          spreadAux_getLsbD 21 _ (3 * i - 1) (by omega),
          spreadAux_getLsbD 21 _ (3 * i - 2) (by omega)]
        simp [BitVec.getLsbD, hmask, Nat.testBit_two_pow_sub_one,
          hi21, e1, e2, e3, e4]
    · simp only [hi21, decide_eq_false_iff_not, Bool.false_and]
      simp [BitVec.getLsbD_and, BitVec.getLsbD, hmask,
        Nat.testBit_two_pow_sub_one, hi21]
      intro _
      rw [show (2097151 : Nat) = 2 ^ 21 - 1 from by decide,
        Nat.testBit_two_pow_sub_one]
      simp [hi21]
  have h1 : compactBV 1 (mortonEncode x y z) = y &&& 0x1FFFFF := by
    apply BitVec.eq_of_getLsbD_eq
    intro i hi
    show (compactAux 1 21 (mortonEncode x y z)).getLsbD i = _
    rw [compactAux_getLsbD 1 21 _ i hi]
    by_cases hi21 : i < 21
    · by_cases hi0 : i = 0
      · subst hi0
        simp only [mortonEncode, BitVec.getLsbD_or,
          BitVec.getLsbD_shiftLeft, spreadBV, BitVec.getLsbD_and, Nat.add_zero]
        rw [spreadAux_getLsbD 21 _ 1 (by omega),
          spreadAux_getLsbD 21 _ 0 (by omega),
          spreadAux_getLsbD 21 _ 0 (by omega)]
        simp [BitVec.getLsbD, hmask, Nat.testBit_two_pow_sub_one]
      · have e1 : (3 * i + 1) % 3 ≠ 0 := by omega
        have e2 : (3 * i + 1 - 1) % 3 = 0 := by omega
        have e3 : (3 * i + 1 - 1) / 3 = i := by omega
        have e4 : (3 * i - 1) % 3 ≠ 0 := by omega
        simp only [mortonEncode, BitVec.getLsbD_or,
          BitVec.getLsbD_shiftLeft, spreadBV, BitVec.getLsbD_and, Nat.add_zero]
        rw [spreadAux_getLsbD 21 _ (3 * i + 1) (by omega),
          spreadAux_getLsbD 21 _ (3 * i + 1 - 1) (by omega),
          spreadAux_getLsbD 21 _ (3 * i + 1 - 2) (by omega)]
        simp [BitVec.getLsbD, hmask, Nat.testBit_two_pow_sub_one,
          hi21, e1, e2, e3, e4]
        intro _
        omega
    · simp only [hi21, decide_eq_false_iff_not, Bool.false_and]
      simp [BitVec.getLsbD_and, BitVec.getLsbD, hmask,
        Nat.testBit_two_pow_sub_one, hi21]
      intro _
      rw [show (2097151 : Nat) = 2 ^ 21 - 1 from by decide,
        Nat.testBit_two_pow_sub_one]
      simp [hi21]
  have h2 : compactBV 2 (mortonEncode x y z) = z &&& 0x1FFFFF := by
    apply BitVec.eq_of_getLsbD_eq
    intro i hi
    show (compactAux 2 21 (mortonEncode x y z)).getLsbD i = _
    rw [compactAux_getLsbD 2 21 _ i hi]
    by_cases hi21 : i < 21
    · by_cases hi0 : i = 0
      · subst hi0
        simp only [mortonEncode, BitVec.getLsbD_or,
          BitVec.getLsbD_shiftLeft, spreadBV, BitVec.getLsbD_and, Nat.add_zero]
        rw [spreadAux_getLsbD 21 _ 2 (by omega),
          spreadAux_getLsbD 21 _ 1 (by omega),
          spreadAux_getLsbD 21 _ 0 (by omega)]
        simp [BitVec.getLsbD, hmask, Nat.testBit_two_pow_sub_one]
      · have e1 : (3 * i + 2) % 3 ≠ 0 := by omega
        have e2 : (3 * i + 1) % 3 ≠ 0 := by omega
        have e3 : (3 * i) % 3 = 0 := by omega
        have e4 : (3 * i) / 3 = i := by omega
        simp only [mortonEncode, BitVec.getLsbD_or,
          BitVec.getLsbD_shiftLeft, spreadBV, BitVec.getLsbD_and, Nat.add_zero]
        rw [spreadAux_getLsbD 21 _ (3 * i + 2) (by omega),
          spreadAux_getLsbD 21 _ (3 * i + 2 - 1) (by omega),
          spreadAux_getLsbD 21 _ (3 * i + 2 - 2) (by omega)]
        simp [BitVec.getLsbD, hmask, Nat.testBit_two_pow_sub_one,
          hi21, e1, e2, e3, e4]
        intro _
        omega
    · simp only [hi21, decide_eq_false_iff_not, Bool.false_and]
      simp [BitVec.getLsbD_and, BitVec.getLsbD, hmask,
        Nat.testBit_two_pow_sub_one, hi21]
      intro _
      rw [show (2097151 : Nat) = 2 ^ 21 - 1 from by decide,
        Nat.testBit_two_pow_sub_one]
      simp [hi21]
  simp only [mortonDecode, h0, h1, h2]

theorem morton_decode_encode_of_lt (x y z : BitVec 64)
    (hx : x < 2097152) (hy : y < 2097152) (hz : z < 2097152) :
    mortonDecode (mortonEncode x y z) = (x, y, z) := by
  rw [morton_decode_encode]
  have hmask : ∀ w : BitVec 64, w < 2097152 → w &&& 0x1FFFFF = w := by
    intro w hw
    apply BitVec.eq_of_toNat_eq
    rw [BitVec.toNat_and]
    have hw' : w.toNat < 2 ^ 21 := hw
    show w.toNat &&& (2 ^ 21 - 1) = w.toNat
    apply Nat.eq_of_testBit_eq
    intro i
    rw [Nat.testBit_and]
    by_cases hi : i < 21
    · have h1 : Nat.testBit (2 ^ 21 - 1) i = true := by
        rw [Nat.testBit_two_pow_sub_one]
        simp [hi]
      simp [h1]
    · have hlt : w.toNat < 2 ^ i := by
        have hle : (2 : Nat) ^ 21 ≤ 2 ^ i :=
          Nat.pow_le_pow_right (by decide) (by omega)
        omega
      have h1 : Nat.testBit w.toNat i = false := by
        unfold Nat.testBit
        simp [Nat.shiftRight_eq_div_pow, Nat.div_eq_of_lt hlt]
      simp [h1]
  rw [hmask x hx, hmask y hy, hmask z hz]


/-! Conservative sphere-tracing step safety (1D sphere, scaled
    integer units as used by fix16/q15/bam16 representations). -/

/-- A sphere-tracing step bounded by the conservative distance
    estimate never overshoots the sphere surface. -/
theorem sdf_step_safe (p center radius step : Int) (hradius : 0 ≤ radius)
    (_hstep : 0 ≤ step)
    (hbound : step ≤ Int.natAbs (p - center) - radius) :
    radius ≤ Int.natAbs
      (p - (if 0 ≤ p - center then step else -step) - center) := by
  by_cases hsign : 0 ≤ p - center <;> simp [hsign] <;> omega

/-- Safety from a conservative underestimate of the distance. -/
theorem sdf_step_safe_of_estimate (p center radius step est : Int)
    (hradius : 0 ≤ radius) (hstep0 : 0 ≤ step)
    (hest : est ≤ Int.natAbs (p - center) - radius)
    (hstep : step ≤ est) :
    radius ≤ Int.natAbs
      (p - (if 0 ≤ p - center then step else -step) - center) :=
  sdf_step_safe p center radius step hradius hstep0 (by omega)

/-- Truncate an integer down to a multiple of the grid `g`
    (the conservative rounding used by fixed-point distance
    estimates). -/
def truncToGrid (g x : Int) : Int := (x / g) * g

theorem truncToGrid_le (g x : Int) (hg : 0 < g) :
    truncToGrid g x ≤ x := by
  unfold truncToGrid
  exact Int.ediv_mul_le x (by omega)

/-- Conservative step: stepping by the grid-truncated distance
    estimate never overshoots the sphere. -/
theorem sdf_step_safe_trunc (g : Int) (hg : 0 < g)
    (p center radius : Int) (hradius : 0 ≤ radius)
    (hout : radius ≤ Int.natAbs (p - center)) :
    radius ≤ Int.natAbs
      (p - (if 0 ≤ p - center then
          truncToGrid g (Int.natAbs (p - center) - radius)
        else -truncToGrid g (Int.natAbs (p - center) - radius)) -
        center) := by
  refine sdf_step_safe p center radius _ hradius ?_ ?_
  · unfold truncToGrid
    exact Int.mul_nonneg (Int.ediv_nonneg (by omega) (by omega)) (by omega)
  · have h := truncToGrid_le g (Int.natAbs (p - center) - radius) hg
    omega

/-- fix16 scaled instance: grid `2^8 = 256` is one ULP of Q8.8
    (`Ty.fix16.fracBits = 8`). -/
theorem sdf_step_safe_fix16 (p center radius : Int)
    (hradius : 0 ≤ radius) (hout : radius ≤ Int.natAbs (p - center)) :
    radius ≤ Int.natAbs
      (p - (if 0 ≤ p - center then
          truncToGrid 256 (Int.natAbs (p - center) - radius)
        else -truncToGrid 256 (Int.natAbs (p - center) - radius)) -
        center) :=
  sdf_step_safe_trunc 256 (by decide) p center radius hradius hout

/-- q15 scaled instance: grid `2^15 = 32768` (Q1.15 ULP). -/
theorem sdf_step_safe_q15 (p center radius : Int)
    (hradius : 0 ≤ radius) (hout : radius ≤ Int.natAbs (p - center)) :
    radius ≤ Int.natAbs
      (p - (if 0 ≤ p - center then
          truncToGrid 32768 (Int.natAbs (p - center) - radius)
        else -truncToGrid 32768 (Int.natAbs (p - center) - radius)) -
        center) :=
  sdf_step_safe_trunc 32768 (by decide) p center radius hradius hout

/-- q12 scaled instance: grid `2^12 = 4096` (Q4.12 ULP). -/
theorem sdf_step_safe_q12 (p center radius : Int)
    (hradius : 0 ≤ radius) (hout : radius ≤ Int.natAbs (p - center)) :
    radius ≤ Int.natAbs
      (p - (if 0 ≤ p - center then
          truncToGrid 4096 (Int.natAbs (p - center) - radius)
        else -truncToGrid 4096 (Int.natAbs (p - center) - radius)) -
        center) :=
  sdf_step_safe_trunc 4096 (by decide) p center radius hradius hout

/-- bam16 scaled instance: grid `2^16 = 65536` (one BAM ULP). -/
theorem sdf_step_safe_bam16 (p center radius : Int)
    (hradius : 0 ≤ radius) (hout : radius ≤ Int.natAbs (p - center)) :
    radius ≤ Int.natAbs
      (p - (if 0 ≤ p - center then
          truncToGrid 65536 (Int.natAbs (p - center) - radius)
        else -truncToGrid 65536 (Int.natAbs (p - center) - radius)) -
        center) :=
  sdf_step_safe_trunc 65536 (by decide) p center radius hradius hout

/-- The SDF grids are exactly one ULP (`2^fracBits`) of each
    fixed-point format in `Types.lean`. -/
theorem sdf_grids_are_ulps :
    (2 ^ Ty.fix16.fracBits : Int) = 256 ∧
      (2 ^ Ty.q15.fracBits : Int) = 32768 ∧
      (2 ^ Ty.q12.fracBits : Int) = 4096 ∧
      (2 ^ Ty.bam16.fracBits : Int) = 65536 := by
  decide

/-! `@diff` / `@adjoint` predicates (kept outside the core kernel
    subset; stated here for completeness). -/

/-- Bounded-difference contract (ULP-style tolerance `eps`). -/
def DiffBound (eps : Int) (f g : Int → Int) : Prop :=
  ∀ x, Int.natAbs (f x - g x) ≤ eps

theorem diffBound_refl (f : Int → Int) : DiffBound 0 f f := by
  intro x
  simp

/-- Adjoint contract: `At` is the adjoint of `A` for `inner`. -/
def AdjointPair {α : Type} (inner : α → α → Int) (A At : α → α) : Prop :=
  ∀ x y, inner (A x) y = inner x (At y)

theorem adjointPair_id {α : Type} (inner : α → α → Int) :
    AdjointPair inner id id := by
  intro x y
  rfl

/-! i16x8 snap overflow-freedom. -/

abbrev Vec8BV := BitVec 16 × BitVec 16 × BitVec 16 × BitVec 16 ×
  BitVec 16 × BitVec 16 × BitVec 16 × BitVec 16

/-- Coordinate extraction for `Vec8BV`. -/
def coordOfBV : Nat → Vec8BV → BitVec 16
  | 0, v => v.1
  | 1, v => v.2.1
  | 2, v => v.2.2.1
  | 3, v => v.2.2.2.1
  | 4, v => v.2.2.2.2.1
  | 5, v => v.2.2.2.2.2.1
  | 6, v => v.2.2.2.2.2.2.1
  | 7, v => v.2.2.2.2.2.2.2
  | _, v => v.1

/-- Signed interpretation of `Vec8BV` lanes. -/
def toIntVec8 (v : Vec8BV) : Vec8 :=
  match v with
  | (a, b, c, d, e, f, g, h) =>
      (sNat 16 a.toNat, sNat 16 b.toNat, sNat 16 c.toNat,
       sNat 16 d.toNat, sNat 16 e.toNat, sNat 16 f.toNat,
       sNat 16 g.toNat, sNat 16 h.toNat)

/-- Reinterpret an integer vector as i16 lanes (wrapping). -/
def fromIntVec8 (w : Vec8) : Vec8BV :=
  match w with
  | (a, b, c, d, e, f, g, h) =>
      (BitVec.ofInt 16 a, BitVec.ofInt 16 b, BitVec.ofInt 16 c,
       BitVec.ofInt 16 d, BitVec.ofInt 16 e, BitVec.ofInt 16 f,
       BitVec.ofInt 16 g, BitVec.ofInt 16 h)


/-- Round down to even in `BitVec 16` (clear the low bit). -/
def roundEven16 (x : BitVec 16) : BitVec 16 := x &&& 0xFFFE

/-- Round up to odd in `BitVec 16` (set the low bit). -/
def roundOdd16 (x : BitVec 16) : BitVec 16 := x ||| 1

/-- Apply a lane function to all 8 lanes. -/
def apply8BV (f : BitVec 16 → BitVec 16) (v : Vec8BV) : Vec8BV :=
  match v with
  | (a, b, c, d, e, g, h, i) => (f a, f b, f c, f d, f e, f g, f h, f i)

/-- Adjust one lane of an i16 vector by `δ` (wrapping). -/
def adjustCoordBV : Nat → BitVec 16 → Vec8BV → Vec8BV
  | 0, δ, v => (v.1 + δ, v.2)
  | 1, δ, v => (v.1, v.2.1 + δ, v.2.2)
  | 2, δ, v => (v.1, v.2.1, v.2.2.1 + δ, v.2.2.2)
  | 3, δ, v => (v.1, v.2.1, v.2.2.1, v.2.2.2.1 + δ, v.2.2.2.2)
  | 4, δ, v => (v.1, v.2.1, v.2.2.1, v.2.2.2.1, v.2.2.2.2.1 + δ,
      v.2.2.2.2.2)
  | 5, δ, v => (v.1, v.2.1, v.2.2.1, v.2.2.2.1, v.2.2.2.2.1,
      v.2.2.2.2.2.1 + δ, v.2.2.2.2.2.2)
  | 6, δ, v => (v.1, v.2.1, v.2.2.1, v.2.2.2.1, v.2.2.2.2.1,
      v.2.2.2.2.2.1, v.2.2.2.2.2.2.1 + δ, v.2.2.2.2.2.2.2)
  | 7, δ, v => (v.1, v.2.1, v.2.2.1, v.2.2.2.1, v.2.2.2.2.1,
      v.2.2.2.2.2.1, v.2.2.2.2.2.2.1, v.2.2.2.2.2.2.2 + δ)
  | _, δ, v => v

/-- The 16 one-lane ±2 adjustments (i16). -/
def adjustCandidatesBV (r : Vec8BV) : List Vec8BV :=
  [adjustCoordBV 0 2 r, adjustCoordBV 0 (-2) r,
   adjustCoordBV 1 2 r, adjustCoordBV 1 (-2) r,
   adjustCoordBV 2 2 r, adjustCoordBV 2 (-2) r,
   adjustCoordBV 3 2 r, adjustCoordBV 3 (-2) r,
   adjustCoordBV 4 2 r, adjustCoordBV 4 (-2) r,
   adjustCoordBV 5 2 r, adjustCoordBV 5 (-2) r,
   adjustCoordBV 6 2 r, adjustCoordBV 6 (-2) r,
   adjustCoordBV 7 2 r, adjustCoordBV 7 (-2) r]

/-- Argmin of squared distance (via signed interpretations) over
    i16 candidates. -/
def argminDistBV (v : Vec8BV) : List Vec8BV → Vec8BV → Vec8BV
  | [], acc => acc
  | c :: cs, acc =>
      argminDistBV v cs
        (if dist2 (toIntVec8 c) (toIntVec8 v) ≤
          dist2 (toIntVec8 acc) (toIntVec8 v) then c else acc)

/-- Nearest scaled-D8 point computed in i16 lanes. -/
def snapEvenBv (v : Vec8BV) : Vec8BV :=
  let r := apply8BV roundEven16 v
  if parityOkEven (toIntVec8 r) then r
  else argminDistBV v (adjustCandidatesBV r) (adjustCoordBV 0 2 r)

/-- Nearest shifted-coset point computed in i16 lanes. -/
def snapOddBv (v : Vec8BV) : Vec8BV :=
  let r := apply8BV roundOdd16 v
  if parityOkOdd (toIntVec8 r) then r
  else argminDistBV v (adjustCandidatesBV r) (adjustCoordBV 0 2 r)

/-- The i16x8 E8 snap, computed with `BitVec 16` lane arithmetic. -/
def snapBv16 (v : Vec8BV) : Vec8BV :=
  if dist2 (toIntVec8 (snapEvenBv v)) (toIntVec8 v) ≤
      dist2 (toIntVec8 (snapOddBv v)) (toIntVec8 v)
  then snapEvenBv v else snapOddBv v


theorem sNat16_ofInt16 (x : Int) (hx1 : -32768 ≤ x) (hx2 : x ≤ 32767) :
    sNat 16 (BitVec.ofInt 16 x).toNat = x := by
  unfold sNat
  rw [BitVec.toNat_ofInt]
  omega


theorem sNat16_add (a b : BitVec 16)
    (ha : Int.natAbs (sNat 16 a.toNat) ≤ 32765)
    (hb : sNat 16 b.toNat = 2 ∨ sNat 16 b.toNat = -2) :
    sNat 16 (a + b).toNat = sNat 16 a.toNat + sNat 16 b.toNat := by
  have ha_eq : a = BitVec.ofInt 16 (sNat 16 a.toNat) := by
    apply BitVec.eq_of_toNat_eq
    rw [BitVec.toNat_ofInt]
    unfold sNat
    by_cases h : a.toNat < 32768 <;> simp [h] <;> omega
  have hb_eq : b = BitVec.ofInt 16 (sNat 16 b.toNat) := by
    apply BitVec.eq_of_toNat_eq
    rw [BitVec.toNat_ofInt]
    unfold sNat
    by_cases h : b.toNat < 32768 <;> simp [h] <;> omega
  have e1 : a + b = BitVec.ofInt 16 (sNat 16 a.toNat + sNat 16 b.toNat) := by
    rw [BitVec.ofInt_add, ← ha_eq, ← hb_eq]
  rw [e1]
  exact sNat16_ofInt16 (sNat 16 a.toNat + sNat 16 b.toNat) (by rcases hb with hb | hb <;> omega)
    (by rcases hb with hb | hb <;> omega)

/-- Splitting the low bit avoids enumerating all 65,536 words in the kernel. -/
private theorem round16_bits (x : BitVec 16) :
    (roundEven16 x).toNat + x.toNat % 2 = x.toNat ∧
    (roundOdd16 x).toNat = (roundEven16 x).toNat + 1 := by
  have hz : roundEven16 x &&& 1 = 0#16 := by
    unfold roundEven16
    rw [BitVec.and_assoc, show ((65534 : BitVec 16) &&& 1) = 0#16 by decide, BitVec.and_zero]
  have hz' : roundEven16 x &&& (x &&& 1) = 0#16 := by
    rw [BitVec.and_comm x, ← BitVec.and_assoc, hz, BitVec.zero_and]
  have hx : roundEven16 x ||| (x &&& 1) = x := by
    unfold roundEven16
    rw [← BitVec.and_or_distrib_left, show ((65534 : BitVec 16) ||| 1) = BitVec.allOnes 16 by decide,
      BitVec.and_allOnes]
  have ho : roundEven16 x ||| 1 = roundOdd16 x := by
    unfold roundOdd16
    conv => rhs; lhs; rw [← hx]
    rw [BitVec.or_assoc, show (x &&& 1 ||| 1) = 1 from by
      conv => lhs; rhs; rw [← BitVec.allOnes_and (x := (1 : BitVec 16))]
      rw [← BitVec.and_or_distrib_right, BitVec.or_allOnes, BitVec.allOnes_and]]
  constructor
  · have h := BitVec.toNat_add_of_and_eq_zero hz'
    rw [BitVec.add_eq_or_of_and_eq_zero _ _ hz', hx, BitVec.toNat_and, show (1 : BitVec 16).toNat = 1 by decide,
      Nat.and_one_is_mod] at h
    exact h.symm
  · have h := BitVec.toNat_add_of_and_eq_zero hz
    rw [BitVec.add_eq_or_of_and_eq_zero _ _ hz, ho, show (1 : BitVec 16).toNat = 1 by decide] at h
    exact h

theorem roundEven16_spec (x : BitVec 16) :
    sNat 16 (roundEven16 x).toNat = roundEven (sNat 16 x.toNat) := by
  have h := (round16_bits x).1
  unfold sNat roundEven
  repeat' first | omega | split

theorem roundOdd16_spec (x : BitVec 16) :
    sNat 16 (roundOdd16 x).toNat = roundOdd (sNat 16 x.toNat) := by
  have h := round16_bits x
  unfold sNat roundOdd
  repeat' first | omega | split

/-- The reference Int-model snap (kept for comparison). -/
def snapBv (v : Vec8BV) : Vec8BV := fromIntVec8 (snap (toIntVec8 v))

theorem coordOfBV_apply8BV (f : BitVec 16 → BitVec 16) (i : Nat)
    (v : Vec8BV) (hi : i < 8) :
    coordOfBV i (apply8BV f v) = f (coordOfBV i v) := by
  obtain ⟨a1, a2, a3, a4, a5, a6, a7, a8⟩ := v
  rcases i with _ | _ | _ | _ | _ | _ | _ | _ | i
  · rfl
  · rfl
  · rfl
  · rfl
  · rfl
  · rfl
  · rfl
  · rfl
  · omega

theorem vec8_eq_of_coordOf (a b : Vec8)
    (h : ∀ i, i < 8 → coordOf i a = coordOf i b) : a = b := by
  obtain ⟨a1, a2, a3, a4, a5, a6, a7, a8⟩ := a
  obtain ⟨b1, b2, b3, b4, b5, b6, b7, b8⟩ := b
  have h0 := h 0 (by omega)
  have h1 := h 1 (by omega)
  have h2 := h 2 (by omega)
  have h3 := h 3 (by omega)
  have h4 := h 4 (by omega)
  have h5 := h 5 (by omega)
  have h6 := h 6 (by omega)
  have h7 := h 7 (by omega)
  simp only [coordOf] at h0 h1 h2 h3 h4 h5 h6 h7
  subst h0; subst h1; subst h2; subst h3
  subst h4; subst h5; subst h6; subst h7
  rfl

theorem coordOf_toIntVec8 (i : Nat) (v : Vec8BV) (hi : i < 8) :
    coordOf i (toIntVec8 v) = sNat 16 (coordOfBV i v).toNat := by
  obtain ⟨a1, a2, a3, a4, a5, a6, a7, a8⟩ := v
  rcases i with _ | _ | _ | _ | _ | _ | _ | _ | i
  · rfl
  · rfl
  · rfl
  · rfl
  · rfl
  · rfl
  · rfl
  · rfl
  · omega

theorem coordOf_fromIntVec8 (i : Nat) (w : Vec8) (hi : i < 8) :
    coordOfBV i (fromIntVec8 w) = BitVec.ofInt 16 (coordOf i w) := by
  obtain ⟨a1, a2, a3, a4, a5, a6, a7, a8⟩ := w
  rcases i with _ | _ | _ | _ | _ | _ | _ | _ | i
  · rfl
  · rfl
  · rfl
  · rfl
  · rfl
  · rfl
  · rfl
  · rfl
  · omega

theorem roundEven_natAbs_le (x : Int) :
    Int.natAbs (roundEven x) ≤ Int.natAbs x + 1 := by
  have h : roundEven x = x ∨ roundEven x = x - 1 := by
    rcases roundEven_sub x with h | h
    · exact Or.inl (by omega)
    · exact Or.inr (by omega)
  rcases h with h | h <;> rw [h] <;> omega

theorem roundOdd_natAbs_le (x : Int) :
    Int.natAbs (roundOdd x) ≤ Int.natAbs x + 1 := by
  have h : roundOdd x = x ∨ roundOdd x = x + 1 := by
    rcases roundOdd_sub x with h | h
    · exact Or.inl (by omega)
    · exact Or.inr (by omega)
  rcases h with h | h <;> rw [h] <;> omega

theorem coordOf_adjustCoord_same (j : Nat) (δ : Int) (r : Vec8)
    (hj : j < 8) :
    coordOf j (adjustCoord j δ r) = coordOf j r + δ := by
  obtain ⟨a1, a2, a3, a4, a5, a6, a7, a8⟩ := r
  rcases j with _ | _ | _ | _ | _ | _ | _ | _ | j
  · rfl
  · rfl
  · rfl
  · rfl
  · rfl
  · rfl
  · rfl
  · rfl
  · exact absurd hj (by omega)

theorem coordOf_adjustCoord_diff (i j : Nat) (δ : Int) (r : Vec8)
    (hi : i < 8) (hj : j < 8) (h : i ≠ j) :
    coordOf i (adjustCoord j δ r) = coordOf i r := by
  obtain ⟨a1, a2, a3, a4, a5, a6, a7, a8⟩ := r
  rcases i with _ | _ | _ | _ | _ | _ | _ | _ | i <;>
    rcases j with _ | _ | _ | _ | _ | _ | _ | _ | j <;>
    simp_all [coordOf, adjustCoord] <;>
    omega

theorem coordOf_adjustCoord_cases (i j : Nat) (δ : Int) (r : Vec8)
    (hi : i < 8) (hj : j < 8) :
    coordOf i (adjustCoord j δ r) = coordOf i r ∨
      coordOf i (adjustCoord j δ r) = coordOf i r + δ := by
  by_cases h : i = j
  · subst h
    exact Or.inr (coordOf_adjustCoord_same i δ r hi)
  · exact Or.inl (coordOf_adjustCoord_diff i j δ r hi hj h)

theorem coordOfBV_adjustCoordBV_same (j : Nat) (δ : BitVec 16)
    (r : Vec8BV) (hj : j < 8) :
    coordOfBV j (adjustCoordBV j δ r) = coordOfBV j r + δ := by
  obtain ⟨a1, a2, a3, a4, a5, a6, a7, a8⟩ := r
  rcases j with _ | _ | _ | _ | _ | _ | _ | _ | j
  · rfl
  · rfl
  · rfl
  · rfl
  · rfl
  · rfl
  · rfl
  · rfl
  · exact absurd hj (by omega)

theorem coordOfBV_adjustCoordBV_diff (i j : Nat) (δ : BitVec 16)
    (r : Vec8BV) (hi : i < 8) (hj : j < 8) (h : i ≠ j) :
    coordOfBV i (adjustCoordBV j δ r) = coordOfBV i r := by
  obtain ⟨a1, a2, a3, a4, a5, a6, a7, a8⟩ := r
  rcases i with _ | _ | _ | _ | _ | _ | _ | _ | i <;>
    rcases j with _ | _ | _ | _ | _ | _ | _ | _ | j <;>
    simp_all [coordOfBV, adjustCoordBV] <;>
    omega

theorem coordOfBV_adjustCoordBV_cases (i j : Nat) (δ : BitVec 16)
    (r : Vec8BV) (hi : i < 8) (hj : j < 8) :
    coordOfBV i (adjustCoordBV j δ r) = coordOfBV i r ∨
      coordOfBV i (adjustCoordBV j δ r) = coordOfBV i r + δ := by
  by_cases h : i = j
  · subst h
    exact Or.inr (coordOfBV_adjustCoordBV_same i δ r hi)
  · exact Or.inl (coordOfBV_adjustCoordBV_diff i j δ r hi hj h)

theorem toIntVec8_adjustCoordBV (j : Nat) (δ : BitVec 16)
    (v : Vec8BV) (hj : j < 8)
    (hδ : sNat 16 δ.toNat = 2 ∨ sNat 16 δ.toNat = -2)
    (hv : ∀ c, c < 8 → Int.natAbs (sNat 16 (coordOfBV c v).toNat) ≤ 32765) :
    toIntVec8 (adjustCoordBV j δ v) =
      adjustCoord j (sNat 16 δ.toNat) (toIntVec8 v) := by
  apply vec8_eq_of_coordOf
  intro k hk
  by_cases hkj : k = j
  · subst hkj
    rw [coordOf_toIntVec8 _ _ hk, coordOfBV_adjustCoordBV_same k δ v hk,
      sNat16_add _ _ (hv k hk) hδ,
      coordOf_adjustCoord_same k (sNat 16 δ.toNat) (toIntVec8 v) hk,
      coordOf_toIntVec8 _ _ hk]
  · rw [coordOf_toIntVec8 _ _ hk,
      coordOfBV_adjustCoordBV_diff k j δ v hk hj hkj,
      coordOf_adjustCoord_diff k j (sNat 16 δ.toNat) (toIntVec8 v) hk hj
        hkj, coordOf_toIntVec8 _ _ hk]

theorem toIntVec8_apply8BV_roundEven16 (v : Vec8BV) :
    toIntVec8 (apply8BV roundEven16 v) =
      apply8 roundEven (toIntVec8 v) := by
  apply vec8_eq_of_coordOf
  intro i hi
  calc coordOf i (toIntVec8 (apply8BV roundEven16 v))
      = sNat 16 (coordOfBV i (apply8BV roundEven16 v)).toNat :=
        coordOf_toIntVec8 i _ hi
    _ = sNat 16 (roundEven16 (coordOfBV i v)).toNat := by
        rw [coordOfBV_apply8BV _ _ _ hi]
    _ = roundEven (sNat 16 (coordOfBV i v).toNat) :=
        roundEven16_spec _
    _ = roundEven (coordOf i (toIntVec8 v)) := by
        rw [coordOf_toIntVec8 _ _ hi]
    _ = coordOf i (apply8 roundEven (toIntVec8 v)) :=
        (coordOf_apply8 roundEven i (toIntVec8 v) hi).symm

theorem toIntVec8_apply8BV_roundOdd16 (v : Vec8BV) :
    toIntVec8 (apply8BV roundOdd16 v) =
      apply8 roundOdd (toIntVec8 v) := by
  apply vec8_eq_of_coordOf
  intro i hi
  calc coordOf i (toIntVec8 (apply8BV roundOdd16 v))
      = sNat 16 (coordOfBV i (apply8BV roundOdd16 v)).toNat :=
        coordOf_toIntVec8 i _ hi
    _ = sNat 16 (roundOdd16 (coordOfBV i v)).toNat := by
        rw [coordOfBV_apply8BV _ _ _ hi]
    _ = roundOdd (sNat 16 (coordOfBV i v).toNat) :=
        roundOdd16_spec _
    _ = roundOdd (coordOf i (toIntVec8 v)) := by
        rw [coordOf_toIntVec8 _ _ hi]
    _ = coordOf i (apply8 roundOdd (toIntVec8 v)) :=
        (coordOf_apply8 roundOdd i (toIntVec8 v) hi).symm

theorem argminDistBV_congr (v : Vec8BV) :
    ∀ (l : List Vec8BV) (acc : Vec8BV),
      toIntVec8 (argminDistBV v l acc) =
        argminDist (toIntVec8 v) (l.map toIntVec8) (toIntVec8 acc) := by
  intro l
  induction l with
  | nil => intro acc; rfl
  | cons c cs ih =>
      intro acc
      have hif : ∀ (P : Prop) [Decidable P] (a b : Vec8BV),
          toIntVec8 (if P then a else b) =
            if P then toIntVec8 a else toIntVec8 b := by
        intro P _ a b
        by_cases h : P <;> simp [h]
      simp only [argminDistBV, argminDist, List.map_cons]
      rw [ih (if dist2 (toIntVec8 c) (toIntVec8 v) ≤
        dist2 (toIntVec8 acc) (toIntVec8 v) then c else acc), hif]

theorem toIntVec8_adjustCandidatesBV (r : Vec8BV)
    (hr : ∀ c, c < 8 →
      Int.natAbs (sNat 16 (coordOfBV c r).toNat) ≤ 32765) :
    (adjustCandidatesBV r).map toIntVec8 =
      adjustCandidates (toIntVec8 r) := by
  apply List.ext_getElem?
  intro i
  rcases i with _ | _ | _ | _ | _ | _ | _ | _ | _ | _ | _ | _ | _ | _ | _ |
    _ | i
  · simp [adjustCandidatesBV, adjustCandidates]
    apply toIntVec8_adjustCoordBV <;> first | omega | decide | exact hr
  · simp [adjustCandidatesBV, adjustCandidates]
    apply toIntVec8_adjustCoordBV <;> first | omega | decide | exact hr
  · simp [adjustCandidatesBV, adjustCandidates]
    apply toIntVec8_adjustCoordBV <;> first | omega | decide | exact hr
  · simp [adjustCandidatesBV, adjustCandidates]
    apply toIntVec8_adjustCoordBV <;> first | omega | decide | exact hr
  · simp [adjustCandidatesBV, adjustCandidates]
    apply toIntVec8_adjustCoordBV <;> first | omega | decide | exact hr
  · simp [adjustCandidatesBV, adjustCandidates]
    apply toIntVec8_adjustCoordBV <;> first | omega | decide | exact hr
  · simp [adjustCandidatesBV, adjustCandidates]
    apply toIntVec8_adjustCoordBV <;> first | omega | decide | exact hr
  · simp [adjustCandidatesBV, adjustCandidates]
    apply toIntVec8_adjustCoordBV <;> first | omega | decide | exact hr
  · simp [adjustCandidatesBV, adjustCandidates]
    apply toIntVec8_adjustCoordBV <;> first | omega | decide | exact hr
  · simp [adjustCandidatesBV, adjustCandidates]
    apply toIntVec8_adjustCoordBV <;> first | omega | decide | exact hr
  · simp [adjustCandidatesBV, adjustCandidates]
    apply toIntVec8_adjustCoordBV <;> first | omega | decide | exact hr
  · simp [adjustCandidatesBV, adjustCandidates]
    apply toIntVec8_adjustCoordBV <;> first | omega | decide | exact hr
  · simp [adjustCandidatesBV, adjustCandidates]
    apply toIntVec8_adjustCoordBV <;> first | omega | decide | exact hr
  · simp [adjustCandidatesBV, adjustCandidates]
    apply toIntVec8_adjustCoordBV <;> first | omega | decide | exact hr
  · simp [adjustCandidatesBV, adjustCandidates]
    apply toIntVec8_adjustCoordBV <;> first | omega | decide | exact hr
  · simp [adjustCandidatesBV, adjustCandidates]
    apply toIntVec8_adjustCoordBV <;> first | omega | decide | exact hr
  · rw [List.getElem?_eq_none (by simp [adjustCandidatesBV]),
      List.getElem?_eq_none (by simp [adjustCandidates])]

theorem toIntVec8_snapEvenBv (v : Vec8BV)
    (hv : ∀ i, i < 8 → Int.natAbs (coordOf i (toIntVec8 v)) ≤ 32764) :
    toIntVec8 (snapEvenBv v) = snapEven (toIntVec8 v) := by
  have hconv := toIntVec8_apply8BV_roundEven16 v
  have hrbound : ∀ c, c < 8 →
      Int.natAbs (sNat 16 (coordOfBV c (apply8BV roundEven16 v)).toNat) ≤
        32765 := by
    intro c hc
    rw [coordOfBV_apply8BV _ _ _ hc, roundEven16_spec,
      ← coordOf_toIntVec8 _ _ hc]
    have h1 := roundEven_natAbs_le (coordOf c (toIntVec8 v))
    have h2 := hv c hc
    omega
  unfold snapEvenBv snapEven
  by_cases hpar : parityOkEven (apply8 roundEven (toIntVec8 v)) = true
  · rw [ite_eq_left hpar]
    have hpar' : parityOkEven (toIntVec8 (apply8BV roundEven16 v)) = true := by
      rw [hconv]; exact hpar
    rw [ite_eq_left hpar']
    exact hconv
  · rw [ite_eq_right hpar]
    have hpar' :
        ¬ parityOkEven (toIntVec8 (apply8BV roundEven16 v)) = true := by
      rw [hconv]; exact hpar
    rw [ite_eq_right hpar', argminDistBV_congr,
      toIntVec8_adjustCandidatesBV _ hrbound]
    congr 1
    · rw [hconv]
    · have hacc := toIntVec8_adjustCoordBV 0 2 (apply8BV roundEven16 v)
        (by omega) (by decide) hrbound
      rw [hconv] at hacc
      exact hacc

theorem toIntVec8_snapOddBv (v : Vec8BV)
    (hv : ∀ i, i < 8 → Int.natAbs (coordOf i (toIntVec8 v)) ≤ 32764) :
    toIntVec8 (snapOddBv v) = snapOdd (toIntVec8 v) := by
  have hconv := toIntVec8_apply8BV_roundOdd16 v
  have hrbound : ∀ c, c < 8 →
      Int.natAbs (sNat 16 (coordOfBV c (apply8BV roundOdd16 v)).toNat) ≤
        32765 := by
    intro c hc
    rw [coordOfBV_apply8BV _ _ _ hc, roundOdd16_spec,
      ← coordOf_toIntVec8 _ _ hc]
    have h1 := roundOdd_natAbs_le (coordOf c (toIntVec8 v))
    have h2 := hv c hc
    omega
  unfold snapOddBv snapOdd
  by_cases hpar : parityOkOdd (apply8 roundOdd (toIntVec8 v)) = true
  · rw [ite_eq_left hpar]
    have hpar' : parityOkOdd (toIntVec8 (apply8BV roundOdd16 v)) = true := by
      rw [hconv]; exact hpar
    rw [ite_eq_left hpar']
    exact hconv
  · rw [ite_eq_right hpar]
    have hpar' :
        ¬ parityOkOdd (toIntVec8 (apply8BV roundOdd16 v)) = true := by
      rw [hconv]; exact hpar
    rw [ite_eq_right hpar', argminDistBV_congr,
      toIntVec8_adjustCandidatesBV _ hrbound]
    congr 1
    · rw [hconv]
    · have hacc := toIntVec8_adjustCoordBV 0 2 (apply8BV roundOdd16 v)
        (by omega) (by decide) hrbound
      rw [hconv] at hacc
      exact hacc

/-- Overflow-freedom of the i16x8 snap: for inputs bounded by
    32764 in absolute value, the i16 snap reinterpreted as signed
    integers equals the mathematical snap (hence lies in the
    scaled E8 lattice, with no wrapping). -/
theorem snapBv16_spec (v : Vec8BV)
    (hv : ∀ i, i < 8 → Int.natAbs (coordOf i (toIntVec8 v)) ≤ 32764) :
    toIntVec8 (snapBv16 v) = snap (toIntVec8 v) ∧
      inE8Scaled (toIntVec8 (snapBv16 v)) := by
  have hev := toIntVec8_snapEvenBv v hv
  have hod := toIntVec8_snapOddBv v hv
  have heq : toIntVec8 (snapBv16 v) = snap (toIntVec8 v) := by
    unfold snapBv16 snap
    rw [hev, hod]
    by_cases hle : dist2 (snapEven (toIntVec8 v)) (toIntVec8 v) ≤
        dist2 (snapOdd (toIntVec8 v)) (toIntVec8 v)
    · rw [ite_eq_left hle, ite_eq_left hle]
      exact hev
    · rw [ite_eq_right hle, ite_eq_right hle]
      exact hod
  refine ⟨heq, ?_⟩
  rw [heq]
  exact snap_mem _



/-- Coordinate vector of a table index (small bounded coords). -/
def coordVecOfNat (i : Nat) : Vec8 :=
  (((i % 32 : Nat) : Int), (((i / 32) % 32 : Nat) : Int),
   0, 0, 0, 0, 0, 0)

/-- Base point of the 256-entry snapped table. -/
def e8pBaseVec (i : Nat) : Vec8 := snap (coordVecOfNat i)

/-- The 256-entry snapped table (every entry a lattice point by
    construction). -/
def e8pSnapTable : List Vec8 := (List.range 256).map e8pBaseVec

theorem e8pSnapTable_length : e8pSnapTable.length = 256 := by
  simp [e8pSnapTable]

theorem e8pSnapTable_mem : ∀ x ∈ e8pSnapTable, inE8Scaled x := by
  intro x hx
  simp only [e8pSnapTable, List.mem_map, List.mem_range] at hx
  obtain ⟨i, _, rfl⟩ := hx
  exact snap_mem _

/-- The E8P codeword table: the 16 Hamming codeword points. -/
def e8pTable : List Vec8 := hammingCodewords.map codewordPoint

theorem e8pTable_length : e8pTable.length = 16 := by
  simp [e8pTable, hammingCodewords]

/-- Every codeword table entry is a scaled E8 point. -/
theorem e8pTable_mem : ∀ x ∈ e8pTable, inE8Scaled x := by
  intro x hx
  simp only [e8pTable, List.mem_map] at hx
  obtain ⟨cw, hc, rfl⟩ := hx
  exact codewordPoint_mem cw hc

/-- Hamming [8,4,4] minimum distance (proved in `Gen.lean` by
    kernel `decide`; restated here as the Phase 6 deliverable). -/
theorem hamming_codewords_min_dist_contracts :
    ∀ a ∈ hammingCodewords, ∀ b ∈ hammingCodewords, a ≠ b →
      4 ≤ hammingDist a b :=
  hamming_codewords_min_dist

/-- Sign-mask decoding on a base point. -/
def e8pDecodePoint (pt : Vec8) (mask : Nat) : Vec8 :=
  (if mask.testBit 0 then -pt.1 else pt.1,
   if mask.testBit 1 then -pt.2.1 else pt.2.1,
   if mask.testBit 2 then -pt.2.2.1 else pt.2.2.1,
   if mask.testBit 3 then -pt.2.2.2.1 else pt.2.2.2.1,
   if mask.testBit 4 then -pt.2.2.2.2.1 else pt.2.2.2.2.1,
   if mask.testBit 5 then -pt.2.2.2.2.2.1 else pt.2.2.2.2.2.1,
   if mask.testBit 6 then -pt.2.2.2.2.2.2.1 else pt.2.2.2.2.2.2.1,
   if mask.testBit 7 then -pt.2.2.2.2.2.2.2 else pt.2.2.2.2.2.2.2)

theorem e8pDecodePoint_codewordPoint (cw : UInt8) (mask : Nat) :
    e8pDecodePoint (codewordPoint cw) mask = e8pDecodeVec cw mask :=
  rfl

/-- Decoding a table entry with an even-weight sign mask stays
    in the scaled E8 lattice. -/
theorem e8pDecodePoint_mem_table :
    ∀ pt ∈ e8pTable, ∀ mask ∈ List.range 256,
      ((List.range 8).filter (fun i => mask.testBit i)).length % 2 = 0 →
      inE8Scaled (e8pDecodePoint pt mask) := by
  intro pt hpt mask hm hev
  simp only [e8pTable, List.mem_map] at hpt
  obtain ⟨cw, hc, rfl⟩ := hpt
  rw [e8pDecodePoint_codewordPoint]
  exact e8pDecodeVec_mem cw hc mask hm hev

theorem sNat16_add_mod4 (a b : BitVec 16) :
    sNat 16 (a + b).toNat % 4 =
      (sNat 16 a.toNat + sNat 16 b.toNat) % 4 := by
  unfold sNat
  rw [BitVec.toNat_add]
  by_cases h1 : a.toNat < 32768 <;> by_cases h2 : b.toNat < 32768 <;>
    by_cases h3 : (a.toNat + b.toNat) % 65536 < 32768 <;>
    simp [h1, h2, h3] <;> omega

theorem mem_adjustBV_even (k : Nat) (δ : BitVec 16) (u : Vec8BV)
    (hk : k < 8) (hδ : sNat 16 δ.toNat = 2 ∨ sNat 16 δ.toNat = -2)
    (heu : ∀ i, i < 8 → evenInt (sNat 16 (coordOfBV i u).toNat))
    (hsum : sum8 (toIntVec8 u) % 4 = 2) :
    inE8Scaled (toIntVec8 (adjustCoordBV k δ u)) := by
  have hcong : ∀ i, i < 8 →
      coordOf i (toIntVec8 (adjustCoordBV k δ u)) % 4 =
        coordOf i (adjustCoord k (sNat 16 δ.toNat) (toIntVec8 u)) % 4 := by
    intro i hi
    by_cases hik : i = k
    · subst hik
      rw [coordOf_toIntVec8 _ _ hi, coordOfBV_adjustCoordBV_same i δ u hi,
        coordOf_adjustCoord_same i (sNat 16 δ.toNat) (toIntVec8 u) hi,
        coordOf_toIntVec8 _ _ hi]
      exact sNat16_add_mod4 _ _
    · rw [coordOf_toIntVec8 _ _ hi,
        coordOfBV_adjustCoordBV_diff i k δ u hi hk hik,
        coordOf_adjustCoord_diff i k (sNat 16 δ.toNat) (toIntVec8 u) hi hk
          hik, coordOf_toIntVec8 _ _ hi]
  have hsumadj : sum8 (adjustCoord k (sNat 16 δ.toNat) (toIntVec8 u)) =
      sum8 (toIntVec8 u) + sNat 16 δ.toNat :=
    sum8_adjustCoord k _ _ hk
  have heven : ∀ i, i < 8 →
      evenInt (coordOf i (toIntVec8 (adjustCoordBV k δ u))) := by
    intro i hi
    rw [coordOf_toIntVec8 _ _ hi]
    by_cases hik : i = k
    · subst hik
      rw [coordOfBV_adjustCoordBV_same i δ u hi]
      have hmod := sNat16_add_mod4 (coordOfBV i u) δ
      have he := heu i hi
      simp only [evenInt] at he ⊢
      rcases hδ with hδ | hδ <;> omega
    · rw [coordOfBV_adjustCoordBV_diff i k δ u hi hk hik]
      exact heu i hi
  have hsum2 : sum8 (toIntVec8 (adjustCoordBV k δ u)) % 4 = 0 := by
    have h0 := hcong 0 (by omega)
    have h1 := hcong 1 (by omega)
    have h2 := hcong 2 (by omega)
    have h3 := hcong 3 (by omega)
    have h4 := hcong 4 (by omega)
    have h5 := hcong 5 (by omega)
    have h6 := hcong 6 (by omega)
    have h7 := hcong 7 (by omega)
    simp only [sum8_eq_coordOf_sum] at hsum hsumadj ⊢
    rcases hδ with hδ | hδ <;> omega
  exact ⟨Or.inl ⟨heven 0 (by omega), heven 1 (by omega), heven 2 (by omega),
    heven 3 (by omega), heven 4 (by omega), heven 5 (by omega),
    heven 6 (by omega), heven 7 (by omega)⟩, hsum2⟩

theorem mem_adjustBV_odd (k : Nat) (δ : BitVec 16) (u : Vec8BV)
    (hk : k < 8) (hδ : sNat 16 δ.toNat = 2 ∨ sNat 16 δ.toNat = -2)
    (heu : ∀ i, i < 8 → oddInt (sNat 16 (coordOfBV i u).toNat))
    (hsum : sum8 (toIntVec8 u) % 4 = 2) :
    inE8Scaled (toIntVec8 (adjustCoordBV k δ u)) := by
  have hcong : ∀ i, i < 8 →
      coordOf i (toIntVec8 (adjustCoordBV k δ u)) % 4 =
        coordOf i (adjustCoord k (sNat 16 δ.toNat) (toIntVec8 u)) % 4 := by
    intro i hi
    by_cases hik : i = k
    · subst hik
      rw [coordOf_toIntVec8 _ _ hi, coordOfBV_adjustCoordBV_same i δ u hi,
        coordOf_adjustCoord_same i (sNat 16 δ.toNat) (toIntVec8 u) hi,
        coordOf_toIntVec8 _ _ hi]
      exact sNat16_add_mod4 _ _
    · rw [coordOf_toIntVec8 _ _ hi,
        coordOfBV_adjustCoordBV_diff i k δ u hi hk hik,
        coordOf_adjustCoord_diff i k (sNat 16 δ.toNat) (toIntVec8 u) hi hk
          hik, coordOf_toIntVec8 _ _ hi]
  have hsumadj : sum8 (adjustCoord k (sNat 16 δ.toNat) (toIntVec8 u)) =
      sum8 (toIntVec8 u) + sNat 16 δ.toNat :=
    sum8_adjustCoord k _ _ hk
  have hodd : ∀ i, i < 8 →
      oddInt (coordOf i (toIntVec8 (adjustCoordBV k δ u))) := by
    intro i hi
    rw [coordOf_toIntVec8 _ _ hi]
    by_cases hik : i = k
    · subst hik
      rw [coordOfBV_adjustCoordBV_same i δ u hi]
      have hmod := sNat16_add_mod4 (coordOfBV i u) δ
      have he := heu i hi
      simp only [oddInt] at he ⊢
      rcases hδ with hδ | hδ <;> omega
    · rw [coordOfBV_adjustCoordBV_diff i k δ u hi hk hik]
      exact heu i hi
  have hsum2 : sum8 (toIntVec8 (adjustCoordBV k δ u)) % 4 = 0 := by
    have h0 := hcong 0 (by omega)
    have h1 := hcong 1 (by omega)
    have h2 := hcong 2 (by omega)
    have h3 := hcong 3 (by omega)
    have h4 := hcong 4 (by omega)
    have h5 := hcong 5 (by omega)
    have h6 := hcong 6 (by omega)
    have h7 := hcong 7 (by omega)
    simp only [sum8_eq_coordOf_sum] at hsum hsumadj ⊢
    rcases hδ with hδ | hδ <;> omega
  exact ⟨Or.inr ⟨hodd 0 (by omega), hodd 1 (by omega), hodd 2 (by omega),
    hodd 3 (by omega), hodd 4 (by omega), hodd 5 (by omega),
    hodd 6 (by omega), hodd 7 (by omega)⟩, hsum2⟩

theorem argminDistBV_spec (v : Vec8BV) :
    ∀ (l : List Vec8BV) (acc : Vec8BV),
      argminDistBV v l acc ∈ acc :: l ∧
        dist2 (toIntVec8 (argminDistBV v l acc)) (toIntVec8 v) ≤
          dist2 (toIntVec8 acc) (toIntVec8 v) ∧
        ∀ c ∈ l, dist2 (toIntVec8 (argminDistBV v l acc)) (toIntVec8 v) ≤
          dist2 (toIntVec8 c) (toIntVec8 v) := by
  intro l
  induction l with
  | nil =>
      intro acc
      exact ⟨by simp [argminDistBV], by simp [argminDistBV], by simp⟩
  | cons a l ih =>
      intro acc
      show argminDistBV v l
          (if dist2 (toIntVec8 a) (toIntVec8 v) ≤
            dist2 (toIntVec8 acc) (toIntVec8 v) then a else acc) ∈
          acc :: a :: l ∧
        dist2 (toIntVec8 (argminDistBV v l
          (if dist2 (toIntVec8 a) (toIntVec8 v) ≤
            dist2 (toIntVec8 acc) (toIntVec8 v) then a else acc)))
          (toIntVec8 v) ≤ dist2 (toIntVec8 acc) (toIntVec8 v) ∧
        ∀ c ∈ a :: l,
          dist2 (toIntVec8 (argminDistBV v l
            (if dist2 (toIntVec8 a) (toIntVec8 v) ≤
              dist2 (toIntVec8 acc) (toIntVec8 v) then a else acc)))
            (toIntVec8 v) ≤ dist2 (toIntVec8 c) (toIntVec8 v)
      have hacc : dist2 (toIntVec8
          (if dist2 (toIntVec8 a) (toIntVec8 v) ≤
            dist2 (toIntVec8 acc) (toIntVec8 v) then a else acc))
          (toIntVec8 v) ≤ dist2 (toIntVec8 acc) (toIntVec8 v) := by
        by_cases hle : dist2 (toIntVec8 a) (toIntVec8 v) ≤
            dist2 (toIntVec8 acc) (toIntVec8 v) <;> simp [hle]
      have haccr : dist2 (toIntVec8
          (if dist2 (toIntVec8 a) (toIntVec8 v) ≤
            dist2 (toIntVec8 acc) (toIntVec8 v) then a else acc))
          (toIntVec8 v) ≤ dist2 (toIntVec8 a) (toIntVec8 v) := by
        by_cases hle : dist2 (toIntVec8 a) (toIntVec8 v) ≤
            dist2 (toIntVec8 acc) (toIntVec8 v) <;> simp [hle] <;> omega
      obtain ⟨hmem, hleacc, hleall⟩ :=
        ih (if dist2 (toIntVec8 a) (toIntVec8 v) ≤
          dist2 (toIntVec8 acc) (toIntVec8 v) then a else acc)
      refine ⟨?_, by omega, ?_⟩
      · by_cases hle : dist2 (toIntVec8 a) (toIntVec8 v) ≤
            dist2 (toIntVec8 acc) (toIntVec8 v)
        · simp only [hle, if_true] at hmem ⊢
          exact List.mem_cons_of_mem acc hmem
        · simp only [hle, if_false] at hmem ⊢
          rcases List.mem_cons.mp hmem with h0 | hm
          · rw [h0]; simp
          · exact List.mem_cons_of_mem acc (List.mem_cons_of_mem a hm)
      · intro c hc
        simp only [List.mem_cons] at hc
        rcases hc with rfl | hc
        · omega
        · exact hleall c hc

set_option maxRecDepth 8192 in
theorem snapEvenBv_mem (v : Vec8BV) :
    inE8Scaled (toIntVec8 (snapEvenBv v)) := by
  have hconv := toIntVec8_apply8BV_roundEven16 v
  unfold snapEvenBv
  by_cases hpar : parityOkEven (toIntVec8 (apply8BV roundEven16 v)) = true
  · rw [ite_eq_left hpar, hconv]
    obtain ⟨hg1, hg2, hg3, hg4, hg5, hg6, hg7, hg8⟩ :=
      apply8_roundEven_even (toIntVec8 v)
    simp only [evenInt] at hg1 hg2 hg3 hg4 hg5 hg6 hg7 hg8
    refine ⟨Or.inl ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩, ?_⟩
    · exact hg1
    · exact hg2
    · exact hg3
    · exact hg4
    · exact hg5
    · exact hg6
    · exact hg7
    · exact hg8
    · have hpar2 : parityOkEven (apply8 roundEven (toIntVec8 v)) = true := by
        rw [← hconv]; exact hpar
      have hsum2 : (sum8 (apply8 roundEven (toIntVec8 v)) / 2) % 2 = 0 := by
        have h := hpar2
        unfold parityOkEven at h
        exact beq_iff_eq.mp h
      simp only [sum8] at hsum2 ⊢
      omega
  · rw [ite_eq_right hpar]
    have hmem := (argminDistBV_spec v (adjustCandidatesBV (apply8BV roundEven16 v))
      (adjustCoordBV 0 2 (apply8BV roundEven16 v))).1
    have hcand : argminDistBV v (adjustCandidatesBV (apply8BV roundEven16 v))
        (adjustCoordBV 0 2 (apply8BV roundEven16 v)) ∈
        adjustCandidatesBV (apply8BV roundEven16 v) := by
      rcases List.mem_cons.mp hmem with h0 | h1
      · rw [h0]; simp [adjustCandidatesBV]
      · exact h1
    have heu : ∀ i, i < 8 →
        evenInt (sNat 16 (coordOfBV i (apply8BV roundEven16 v)).toNat) := by
      intro i hi
      rw [coordOfBV_apply8BV _ _ _ hi, roundEven16_spec]
      unfold evenInt roundEven
      by_cases h : sNat 16 (coordOfBV i v).toNat % 2 = 0 <;> simp [h] <;>
        omega
    have hsum : sum8 (toIntVec8 (apply8BV roundEven16 v)) % 4 = 2 := by
      have hne : (sum8 (toIntVec8 (apply8BV roundEven16 v)) / 2) % 2 ≠ 0 := by
        intro hc
        apply hpar
        simp [parityOkEven, hc]
      have hev := apply8_roundEven_even (toIntVec8 v)
      obtain ⟨g1, g2, g3, g4, g5, g6, g7, g8⟩ := hev
      simp only [evenInt] at g1 g2 g3 g4 g5 g6 g7 g8
      rw [hconv] at hne ⊢
      simp only [sum8] at hne ⊢
      omega
    simp only [adjustCandidatesBV, List.mem_cons, List.not_mem_nil,
      or_false] at hcand
    simp only [adjustCandidatesBV] at ⊢
    rcases hcand with h0 | h0 | h0 | h0 | h0 | h0 | h0 | h0 |
      h0 | h0 | h0 | h0 | h0 | h0 | h0 | h0 <;> rw [h0] <;>
      exact mem_adjustBV_even _ _ _ (by omega) (by decide) heu hsum

set_option maxRecDepth 8192 in
theorem snapOddBv_mem (v : Vec8BV) :
    inE8Scaled (toIntVec8 (snapOddBv v)) := by
  have hconv := toIntVec8_apply8BV_roundOdd16 v
  unfold snapOddBv
  by_cases hpar : parityOkOdd (toIntVec8 (apply8BV roundOdd16 v)) = true
  · rw [ite_eq_left hpar, hconv]
    obtain ⟨hg1, hg2, hg3, hg4, hg5, hg6, hg7, hg8⟩ :=
      apply8_roundOdd_odd (toIntVec8 v)
    simp only [oddInt] at hg1 hg2 hg3 hg4 hg5 hg6 hg7 hg8
    refine ⟨Or.inr ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩, ?_⟩
    · exact hg1
    · exact hg2
    · exact hg3
    · exact hg4
    · exact hg5
    · exact hg6
    · exact hg7
    · exact hg8
    · have hpar2 : parityOkOdd (apply8 roundOdd (toIntVec8 v)) = true := by
        rw [← hconv]; exact hpar
      have hsum2 : ((sum8 (apply8 roundOdd (toIntVec8 v)) - 8) / 2) % 2 = 0 := by
        have h := hpar2
        unfold parityOkOdd at h
        exact beq_iff_eq.mp h
      simp only [sum8] at hsum2 ⊢
      omega
  · rw [ite_eq_right hpar]
    have hmem := (argminDistBV_spec v (adjustCandidatesBV (apply8BV roundOdd16 v))
      (adjustCoordBV 0 2 (apply8BV roundOdd16 v))).1
    have hcand : argminDistBV v (adjustCandidatesBV (apply8BV roundOdd16 v))
        (adjustCoordBV 0 2 (apply8BV roundOdd16 v)) ∈
        adjustCandidatesBV (apply8BV roundOdd16 v) := by
      rcases List.mem_cons.mp hmem with h0 | h1
      · rw [h0]; simp [adjustCandidatesBV]
      · exact h1
    have heu : ∀ i, i < 8 →
        oddInt (sNat 16 (coordOfBV i (apply8BV roundOdd16 v)).toNat) := by
      intro i hi
      rw [coordOfBV_apply8BV _ _ _ hi, roundOdd16_spec]
      unfold oddInt roundOdd
      by_cases h : sNat 16 (coordOfBV i v).toNat % 2 = 0 <;> simp [h] <;>
        omega
    have hsum : sum8 (toIntVec8 (apply8BV roundOdd16 v)) % 4 = 2 := by
      have hne : ((sum8 (toIntVec8 (apply8BV roundOdd16 v)) - 8) / 2) % 2 ≠ 0 := by
        intro hc
        apply hpar
        simp [parityOkOdd, hc]
      have hev := apply8_roundOdd_odd (toIntVec8 v)
      obtain ⟨g1, g2, g3, g4, g5, g6, g7, g8⟩ := hev
      simp only [oddInt] at g1 g2 g3 g4 g5 g6 g7 g8
      rw [hconv] at hne ⊢
      simp only [sum8] at hne ⊢
      omega
    simp only [adjustCandidatesBV, List.mem_cons, List.not_mem_nil,
      or_false] at hcand
    simp only [adjustCandidatesBV] at ⊢
    rcases hcand with h0 | h0 | h0 | h0 | h0 | h0 | h0 | h0 |
      h0 | h0 | h0 | h0 | h0 | h0 | h0 | h0 <;> rw [h0] <;>
      exact mem_adjustBV_odd _ _ _ (by omega) (by decide) heu hsum

/-- The i16 snap always lands in the scaled E8 lattice (full
    i16 domain: wrapping ±2 adjustments preserve coordinate
    parity and the sum mod 4). -/
theorem snapBv16_mem_all (v : Vec8BV) :
    inE8Scaled (toIntVec8 (snapBv16 v)) := by
  unfold snapBv16
  by_cases hle : dist2 (toIntVec8 (snapEvenBv v)) (toIntVec8 v) ≤
      dist2 (toIntVec8 (snapOddBv v)) (toIntVec8 v)
  · rw [ite_eq_left hle]
    exact snapEvenBv_mem v
  · rw [ite_eq_right hle]
    exact snapOddBv_mem v

/-- Optimality of the i16 snap on the non-wrapping domain. -/
theorem snapBv16_optimal_on_domain (v : Vec8BV) (w : Vec8)
    (hv : ∀ i, i < 8 → Int.natAbs (coordOf i (toIntVec8 v)) ≤ 32764)
    (hw : inE8Scaled w) :
    dist2 (toIntVec8 (snapBv16 v)) (toIntVec8 v) ≤
      dist2 w (toIntVec8 v) := by
  have heq := (snapBv16_spec v hv).1
  rw [heq]
  exact snap_optimal _ w hw

end WrelaSpec

